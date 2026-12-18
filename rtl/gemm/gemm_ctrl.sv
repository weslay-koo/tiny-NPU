// =============================================================================
// GEMM Controller - Tiled data flow for systolic array
// Loads A and B matrices from SRAM into internal buffers, then streams
// staggered data into the systolic array and stores requantized results.
// Supports M/N/K tiling for dimensions exceeding the 16x16 systolic array.
// K-tiling uses an external ACC SRAM to accumulate int32 partial sums
// across K-tiles before final requantization.
// Supports INT8 and FP16 data types.
// =============================================================================
`default_nettype none

module gemm_ctrl
    import npu_pkg::*;
    import isa_pkg::*;
    import fp16_utils_pkg::*;
#(
    parameter int ARRAY_M     = 16,
    parameter int ARRAY_N     = 16,
    parameter int DATA_W      = 8,
    parameter int ACC_W       = 32,
    parameter int SRAM_ADDR_W = 16
)(
    input  wire                          clk,
    input  wire                          rst_n,

    // Command interface
    input  wire                          cmd_valid,
    input  wire  [15:0]                  cmd_src0,
    input  wire  [15:0]                  cmd_src1,
    input  wire  [15:0]                  cmd_dst,
    input  wire  [15:0]                  cmd_M,
    input  wire  [15:0]                  cmd_N,
    input  wire  [15:0]                  cmd_K,
    input  wire  [7:0]                   cmd_flags,
    input  wire  [15:0]                  cmd_imm,
    input  wire                          cmd_dtype,    // 0=INT8, 1=FP16

    // SRAM read port (one byte per cycle, 1-cycle read latency)
    output logic                         sram_rd_en,
    output logic [SRAM_ADDR_W-1:0]       sram_rd_addr,
    input  wire  [DATA_W-1:0]            sram_rd_data,

    // SRAM write port (one byte per cycle, no latency)
    output logic                         sram_wr_en,
    output logic [SRAM_ADDR_W-1:0]       sram_wr_addr,
    output logic [DATA_W-1:0]            sram_wr_data,

    // ACC SRAM interface (for K-tiling accumulation)
    output logic                         acc_rd_en,
    output logic [7:0]                   acc_rd_addr,
    input  wire  signed [ACC_W-1:0]      acc_rd_data,
    output logic                         acc_wr_en,
    output logic [7:0]                   acc_wr_addr,
    output logic signed [ACC_W-1:0]      acc_wr_data,

    // Systolic array interface
    output logic                         sa_clear,
    output logic                         sa_en,
    output logic signed [DATA_W-1:0]     sa_a_col [ARRAY_M],
    output logic signed [DATA_W-1:0]     sa_b_row [ARRAY_N],
    input  wire  signed [ACC_W-1:0]      sa_acc   [ARRAY_M][ARRAY_N],

    // FP16 systolic array interface
    output logic                         dtype_fp16,
    output logic signed [15:0]           sa_a_col_fp16 [ARRAY_M],
    output logic signed [15:0]           sa_b_row_fp16 [ARRAY_N],

    // Status
    output logic                         busy,
    output logic                         done,
    output logic [15:0]                  dbg_c_base
);


    // =========================================================================
    // State machine
    // =========================================================================
    typedef enum logic [3:0] {
        ST_IDLE,
        ST_SETUP,
        ST_TILE_SETUP,
        ST_LOAD_A,
        ST_LOAD_B,
        ST_CLEAR,
        ST_STREAM,
        ST_STORE,
        ST_TILE_NEXT,
        ST_DONE
    } state_t;

    state_t state, state_next;

    // =========================================================================
    // Registered command fields
    // =========================================================================
    logic [15:0] r_src0, r_src1, r_dst;
    logic [15:0] r_M, r_N, r_K;
    logic        r_transpose_b;
    logic        r_do_requant;
    // Cross-command K accumulation (one 16x16 output tile, the ACC SRAM):
    //   ACCUMULATE   : the first K tile of this command adds into the ACC SRAM
    //                  instead of overwriting it
    //   ACC_NO_STORE : the last K tile writes the sum back to the ACC SRAM
    //                  instead of requantizing/storing it to the byte SRAM
    //   0/0 normal GEMM, 0/1 start a sum (keep it), 1/1 middle K segment,
    //   1/0 last K segment (accumulate, then requant + store)
    logic        r_accumulate, r_acc_no_store;
    logic [7:0]  r_scale, r_shift;

    // Effective dimensions for current tile (clamped to array size)
    logic [4:0]  m_eff, n_eff, k_eff;

    // =========================================================================
    // Tile counters
    // =========================================================================
    // Tile counters: 8 bits, so one GEMM may span up to 255 tiles per
    // dimension (M, N, K up to 4080).  The practical limit is the 64 KB
    // byte SRAM: A is M*K bytes, B is N*K (or K*N) bytes and C is M*N bytes,
    // all of which must fit; e.g. K = 512 allows at most 8 m tiles.
    localparam int TILE_W = 8;
    logic [TILE_W-1:0] m_tile_r, n_tile_r, k_tile_r;     // current tile indices
    logic [TILE_W-1:0] m_tiles_r, n_tiles_r, k_tiles_r;  // total tiles per dimension

    // Tile base addresses (precomputed in ST_TILE_SETUP)
    logic [15:0] a_tile_base, b_tile_base, c_tile_base;
    // Debug-only readback of the output tile base (0x4C in the test kernel).
    assign dbg_c_base = c_tile_base;

    // Tile bases are running counters instead of "base + index * stride"
    // sums.  Every term of those sums was synthesised into a DSP48E2 with its
    // clock tied low, and the post-synthesis netlist then produced every tile
    // base one byte short (first A read at 0x3FF instead of 0x000, first C
    // write at 0x1FF instead of 0x200) while RTL simulation was correct.
    // The counters are updated in ST_TILE_NEXT with plain additions:
    //   a = src0 + m*S_K + k*N16          (S_K = 16*K, x2 in FP16)
    //   b = src1 + n*S_K + k*N16          (B transposed)
    //     = src1 + k*S_N + n*N16          (S_N = 16*N, x2 in FP16)
    //   c = dst + m*S_N + n*N16           (S_N = 16*N, N16 = 16; x2 in FP16)
    // N16 is 16 in INT8 mode and 32 in FP16 mode.  a_m/a_n (b_m/b_n, c_m/c_n)
    // hold the value for the current m index (n index); *_tile_base holds the
    // value for the current k index.
    logic [15:0] a_m_q, a_n_q, b_m_q, b_n_q, c_m_q, c_n_q;
    logic [15:0] s_k_q;           // 16 * r_K   (32 * r_K in FP16)
    logic [15:0] s_n_q;           // 16 * r_N   (32 * r_N in FP16)
    logic [15:0] n16_q;           // 16         (32 in FP16)
    logic [15:0] b_k_stride_q;    // B step per k index
    logic [15:0] b_n_stride_q;    // B step per n index
    logic [15:0] c_m_stride_q;    // C step per m index: 16 rows * N bytes (x2 in FP16)
    logic [15:0] c_n_stride_q;    // C step per n index: 16 columns (32 bytes in FP16)
    // Store address: row offset register replaces store_row * r_N
    logic [15:0] st_row_off_q;    // store_row * C row stride

    // Store pipeline phase (see ST_STORE).  The accumulator readout (256:1
    // mux) always ends at a register, and so do the requantize multiply, the
    // shift/saturate logic and the FP32->FP16 conversion.  The byte SRAM data
    // pin is driven by a register through a 2:1 select only.
    //   PH_SEL  : select the accumulator element, issue the ACC SRAM read
    //   PH_SUM  : register acc_rd_data + acc_sel_q (multi-K read-modify-write)
    //   PH_PROD : register the four pair sums of acc * scale (stage 1)
    //   PH_RQ1  : requantize only: register their sum, acc * scale (stage 2)
    //   PH_RQ2  : requantize only: register the rounded product shifted by
    //             shift[3:0] (stage 3)
    //   PH_DATA : register the output byte (stage 2 of the requantize tail:
    //             shift by shift[7:4]<<4 and saturate, or saturate only)
    //             and the FP16 value of the element
    //   PH_WR   : write beat (byte SRAM / ACC SRAM), low byte for FP16 last tile
    //   PH_WR2  : high byte for the FP16 last K-tile
    // Elements written to the ACC SRAM (first K-tile, middle K-tiles) skip
    // PH_PROD / PH_RQ1 / PH_DATA: their data already comes from a register.
    localparam logic [2:0] PH_SEL = 3'd0, PH_SUM = 3'd1, PH_PROD = 3'd2,
                          PH_DATA = 3'd3, PH_WR = 3'd4, PH_WR2 = 3'd5, PH_RQ1 = 3'd6, PH_RQ2 = 3'd7;
    logic [2:0] store_phase;

    // Registered accumulator readout and the addresses that go with it
    logic signed [ACC_W-1:0]  acc_sel_q;    // selected accumulator element
    logic signed [ACC_W-1:0]  acc_sum_q;    // acc_rd_data + acc_sel_q
    logic [SRAM_ADDR_W-1:0]   wr_addr_q;    // output (byte) SRAM write address
    logic [7:0]               acc_addr_q;   // ACC SRAM element address
    // Requantize product tree.  |acc * scale| < 2^(ACC_W+8), so ACC_W+9-bit
    // signed partial sums cannot overflow; every term has the sign of acc.
    localparam int RQ_W = ACC_W + 9;
    logic signed [RQ_W-1:0]   rq_s01_q, rq_s23_q, rq_s45_q, rq_s67_q;   // pair sums (PH_PROD)
    logic signed [63:0]       rq_prod_q;    // acc * scale (PH_RQ1)
    logic signed [63:0]       rq_lo_q;      // rounded product >> shift[3:0] (PH_RQ2)
    logic [7:0]               rq_sh_hi_q;   // remaining shift, multiple of 16
    logic signed [ACC_W-1:0]  acc_dq;       // accumulator value, delayed to PH_DATA
    logic signed [7:0]        wr_data_q;    // byte written to the output SRAM in PH_WR
    logic [15:0]              fp16_q;       // FP16 value written in PH_WR / PH_WR2

    // acc * scale (unsigned 8-bit scale) as a balanced tree over the addends
    // selected by the scale bits.  Same result as 64'(acc) * 64'(scale): the
    // product fits in 41 bits, so no signed overflow can occur.  Three adder
    // levels replace a bare DSP multiply, whose input-to-P-register delay
    // alone is about 2.3 ns.
    // acc * scale as a tree over the addends selected by the scale bits,
    // split over two register stages: the four pair sums in PH_PROD, their
    // sum in PH_RQ1.  Same result as 64'(acc) * 64'(scale): the product fits
    // in ACC_W+8 bits, so the narrower partial sums are exact.
    function automatic logic signed [RQ_W-1:0] rq_term(
        input logic signed [ACC_W-1:0] acc,
        input logic                    sel,
        input int                      b
    );
        return sel ? (RQ_W'(acc) <<< b) : '0;
    endfunction

    function automatic logic signed [RQ_W-1:0] rq_pair(
        input logic signed [ACC_W-1:0] acc,
        input logic [1:0]              sc,
        input int                      b0
    );
        return rq_term(acc, sc[0], b0) + rq_term(acc, sc[1], b0 + 1);
    endfunction

    // Stage 1 of the requantize tail: round to nearest and shift by the low
    // 4 bits of the shift amount.  Together with requant_stage2 this equals
    // requant_finish below: an arithmetic shift by s is the shift by s[3:0]
    // followed by the shift by s[7:4]<<4 (a second shift of 64 or more
    // yields the sign bits only, exactly like a single large shift).
    function automatic logic signed [63:0] requant_stage1(
        input logic signed [63:0] product,
        input logic [7:0]         shift
    );
        logic signed [63:0] rounded;
        if (shift > 0)
            rounded = product + (64'sd1 <<< (shift - 1));
        else
            rounded = product;
        return rounded >>> shift[3:0];
    endfunction

    // Stage 2 of the requantize tail: the remaining shift and saturation.
    function automatic logic signed [7:0] requant_stage2(
        input logic signed [63:0] lo,
        input logic [7:0]         sh_hi
    );
        logic signed [31:0] shifted;
        shifted = 32'(lo >>> sh_hi);
        return saturate_i8(shifted);
    endfunction

    // Second half of npu_pkg::requantize, kept as the reference the two
    // stages above must reproduce: round to nearest, arithmetic shift,
    // saturate to int8.  Not used by the data path itself.
    function automatic logic signed [7:0] requant_finish(
        input logic signed [63:0] product,
        input logic [7:0]         shift
    );
        logic signed [63:0] rounded;
        logic signed [31:0] shifted;
        if (shift > 0)
            rounded = product + (64'sd1 <<< (shift - 1));
        else
            rounded = product;
        shifted = 32'(rounded >>> shift);
        return saturate_i8(shifted);
    endfunction

    // Registered array controls: asserted for exactly the cycles spent in
    // ST_STREAM / ST_CLEAR, without decoding the state register on a
    // high-fanout net.
    // Fanout limits.  sa_en_q drives every PE of the array (about 1500
    // loads through sa_en); sa_clear_q feeds the per-MAC clear registers.
    // With a single driving register the far PEs saw a 2.7 ns route, which
    // made this the worst setup family of the 004b bitstream (+0.003 ns).
    // The attribute only makes synthesis place register copies next to their
    // loads (64 loads per copy); the enable keeps its cycle relative to the
    // stream data.
    (* max_fanout = 64 *) logic sa_en_q;
    (* max_fanout = 64 *) logic sa_clear_q;

    // Registered stream vectors (one cycle ahead of stream_cnt): the inputs
    // of the first PE row/column feed the DSP multipliers directly, so they
    // must not be driven by the stream counter through the buffer read mux.
    logic signed [DATA_W-1:0] sa_a_col_q      [ARRAY_M];
    logic signed [DATA_W-1:0] sa_b_row_q      [ARRAY_N];
    logic signed [15:0]       sa_a_col_fp16_q [ARRAY_M];
    logic signed [15:0]       sa_b_row_fp16_q [ARRAY_N];

    // =========================================================================
    // Internal buffers: A[ARRAY_M][ARRAY_N], B[ARRAY_N][ARRAY_N]
    // =========================================================================
    logic signed [DATA_W-1:0] buf_a [ARRAY_M][ARRAY_N];
    logic signed [DATA_W-1:0] buf_b [ARRAY_N][ARRAY_N];

    // FP16 buffers
    logic signed [15:0] buf_a_fp16 [ARRAY_M][ARRAY_N];
    logic signed [15:0] buf_b_fp16 [ARRAY_N][ARRAY_N];

    // FP16 mode register
    logic        r_dtype;    // 0=INT8, 1=FP16
    logic        load_byte;  // 0=low byte, 1=high byte (FP16 mode)
    logic        store_byte; // 0=low byte, 1=high byte (FP16 store)
    logic [7:0]  lo_byte;    // temp storage for low byte during FP16 load
    wire  [15:0] c_row_stride = r_dtype ? {r_N[14:0], 1'b0} : r_N;   // C row stride (2 bytes/element in FP16)

    // =========================================================================
    // Counters
    // =========================================================================
    logic [4:0]  load_row, load_col;  // row/col for LOAD_A and LOAD_B
    // Load pipeline: LP_ISSUE (read address), LP_CAP (BRAM data -> rd_q),
    // LP_WRITE (rd_q -> buffer).  rd_q is the local capture register that
    // keeps the SRAM read-data fan-out off the BRAM output pin.
    localparam logic [1:0] LP_ISSUE = 2'd0, LP_CAP = 2'd1, LP_WRITE = 2'd2;
    logic [1:0]  load_phase;
    logic [DATA_W-1:0] rd_q;
    // Load address offsets.  An element is read at
    //   A          : a_tile_base + load_row * stride_K + load_col
    //   B          : b_tile_base + load_row * stride_N + load_col
    //   B transp.  : b_tile_base + load_col * stride_K + load_row
    // (stride x2 and a byte offset in FP16 mode).  The row/column products
    // are kept in registers updated on the same clock edge as the counters,
    // so the SRAM address pin is fed by registers and two adders instead of
    // a multiplier on r_K / r_N.
    logic [15:0] row_off_q;   // load_row * stride (A: stride_K, B: stride_N)
    logic [15:0] col_off_q;   // load_col * stride_K (B transposed)
    wire  [15:0] k_stride = r_dtype ? {r_K[14:0], 1'b0} : r_K;
    wire  [15:0] n_stride = r_dtype ? {r_N[14:0], 1'b0} : r_N;
    logic [5:0]  stream_cnt;          // streaming cycle counter
    logic [5:0]  stream_total;        // k_eff + m_eff + n_eff - 1
    logic [4:0]  store_row, store_col;

    // =========================================================================
    // State register
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= ST_IDLE;
        else
            state <= state_next;
    end

    // =========================================================================
    // Helper: does this GEMM need multi-K-tile accumulation?
    // =========================================================================
    wire multi_k = (k_tiles_r > TILE_W'(1));
    wire last_k_tile = (k_tile_r == k_tiles_r - TILE_W'(1));
    wire first_k_tile = (k_tile_r == TILE_W'(0));
    // The ACC SRAM is used by multi-K commands and by any command with the
    // accumulation flags; the plain single-K command keeps its direct path.
    wire use_acc          = multi_k | r_accumulate | r_acc_no_store;
    wire acc_first_write  = use_acc & first_k_tile & ~r_accumulate;   // overwrite ACC with this tile
    wire acc_needs_read   = use_acc & ~acc_first_write;               // read-modify-write
    wire acc_last_store   = use_acc & last_k_tile & ~r_acc_no_store; // requant + store to the byte SRAM

    // =========================================================================
    // Next-state logic
    // =========================================================================
    always_comb begin
        state_next = state;

        case (state)
            ST_IDLE: begin
                if (cmd_valid)
                    state_next = ST_SETUP;
            end

            ST_SETUP: begin
                state_next = ST_TILE_SETUP;
            end

            ST_TILE_SETUP: begin
                state_next = ST_LOAD_A;
            end

            ST_LOAD_A: begin
                if (r_dtype) begin
                    if (load_phase == LP_WRITE && load_byte && load_row == m_eff - 5'd1 && load_col == k_eff - 5'd1)
                        state_next = ST_LOAD_B;
                end else begin
                    if (load_phase == LP_WRITE && load_row == m_eff - 5'd1 && load_col == k_eff - 5'd1)
                        state_next = ST_LOAD_B;
                end
            end

            ST_LOAD_B: begin
                if (r_dtype) begin
                    if (load_phase == LP_WRITE && load_byte && load_row == k_eff - 5'd1 && load_col == n_eff - 5'd1)
                        state_next = ST_CLEAR;
                end else begin
                    if (load_phase == LP_WRITE && load_row == k_eff - 5'd1 && load_col == n_eff - 5'd1)
                        state_next = ST_CLEAR;
                end
            end

            ST_CLEAR: begin
                state_next = ST_STREAM;
            end

            ST_STREAM: begin
                if (stream_cnt == stream_total)
                    state_next = ST_STORE;
            end

            ST_STORE: begin
                // Determine when store is complete based on K-tiling mode.
                // The store is pipelined: a write only lands in PH_WR (PH_WR2),
                // so completion is checked on the write beat of the last element.
                if (!use_acc) begin
                    if (r_dtype) begin
                        // FP16 single-K: 2 bytes per element
                        if (store_byte && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                            state_next = ST_TILE_NEXT;
                    end else begin
                        // INT8 single K-tile: select beat + write beat per element
                        if (store_phase == PH_WR && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                            state_next = ST_TILE_NEXT;
                    end
                end else begin
                    if (acc_first_write) begin
                        // First K-tile without accumulation: select beat + ACC write beat
                        if (store_phase == PH_WR && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                            state_next = ST_TILE_NEXT;
                    end else begin
                        // Read-modify-write tiles: select, sum, write (+ second byte for FP16 last)
                        if (r_dtype && acc_last_store) begin
                            if (store_phase == PH_WR2 && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                                state_next = ST_TILE_NEXT;
                        end else begin
                            if (store_phase == PH_WR && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                                state_next = ST_TILE_NEXT;
                        end
                    end
                end
            end

            ST_TILE_NEXT: begin
                // Advance tile counters: inner=k, middle=n, outer=m
                if (k_tile_r < k_tiles_r - TILE_W'(1))
                    state_next = ST_TILE_SETUP;
                else if (n_tile_r < n_tiles_r - TILE_W'(1))
                    state_next = ST_TILE_SETUP;
                else if (m_tile_r < m_tiles_r - TILE_W'(1))
                    state_next = ST_TILE_SETUP;
                else
                    state_next = ST_DONE;
            end

            ST_DONE: begin
                state_next = ST_IDLE;
            end

            default: state_next = ST_IDLE;
        endcase
    end

    // =========================================================================
    // ACC SRAM address for current store element
    // =========================================================================
    logic [7:0] acc_elem_addr;
    assign acc_elem_addr = {3'b0, store_row} * {3'b0, n_eff} + {3'b0, store_col};

    // =========================================================================
    // Output logic (active-low reset defaults)
    // =========================================================================
    always_comb begin
        // Defaults
        sram_rd_en   = 1'b0;
        sram_rd_addr = '0;
        sram_wr_en   = 1'b0;
        sram_wr_addr = '0;
        sram_wr_data = '0;
        sa_clear     = sa_clear_q;
        sa_en        = sa_en_q;
        busy         = (state != ST_IDLE);
        done         = 1'b0;

        acc_rd_en    = 1'b0;
        acc_rd_addr  = '0;
        acc_wr_en    = 1'b0;
        acc_wr_addr  = '0;
        acc_wr_data  = '0;

        // Stream vectors come from registers (see the sequential block)
        for (int i = 0; i < ARRAY_M; i++) sa_a_col[i] = sa_a_col_q[i];
        for (int j = 0; j < ARRAY_N; j++) sa_b_row[j] = sa_b_row_q[j];

        dtype_fp16 = r_dtype;
        for (int i = 0; i < ARRAY_M; i++) sa_a_col_fp16[i] = sa_a_col_fp16_q[i];
        for (int j = 0; j < ARRAY_N; j++) sa_b_row_fp16[j] = sa_b_row_fp16_q[j];

        case (state)
            ST_IDLE: begin
                busy = 1'b0;
            end

            ST_LOAD_A: begin
                if (load_phase == LP_ISSUE) begin
                    sram_rd_en   = 1'b1;
                    if (r_dtype)
                        sram_rd_addr = a_tile_base + row_off_q + ({11'b0, load_col} << 1) + {15'b0, load_byte};
                    else
                        sram_rd_addr = a_tile_base + row_off_q + {11'b0, load_col};
                end
            end

            ST_LOAD_B: begin
                if (load_phase == LP_ISSUE) begin
                    sram_rd_en = 1'b1;
                    if (r_dtype) begin
                        if (r_transpose_b)
                            sram_rd_addr = b_tile_base + col_off_q + ({11'b0, load_row} << 1) + {15'b0, load_byte};
                        else
                            sram_rd_addr = b_tile_base + row_off_q + ({11'b0, load_col} << 1) + {15'b0, load_byte};
                    end else begin
                        if (r_transpose_b)
                            sram_rd_addr = b_tile_base + col_off_q + {11'b0, load_row};
                        else
                            sram_rd_addr = b_tile_base + row_off_q + {11'b0, load_col};
                    end
                end
            end

            ST_CLEAR: begin
                // sa_clear_q is asserted for this state (registered from state_next)
            end

            ST_STREAM: begin
                // sa_en_q is asserted for this state (registered from state_next).
                // The a/b stream vectors are registered one cycle ahead in the
                // sequential block, so the first PE row/column (whose inputs
                // feed the DSP multipliers directly) is driven by flops.
            end

            ST_STORE: begin
                if (!use_acc) begin
                    // === Single K-tile ===
                    if (r_dtype) begin
                        // FP16: convert FP32 acc to FP16, write 2 bytes
                        automatic logic [15:0] fp16_val = fp32_to_fp16(sa_acc[store_row[3:0]][store_col[3:0]]);
                        sram_wr_en   = 1'b1;
                        sram_wr_addr = c_tile_base + st_row_off_q + ({11'b0, store_col} << 1) + {15'b0, store_byte};
                        sram_wr_data = store_byte ? fp16_val[15:8] : fp16_val[7:0];
                    end else begin
                        // INT8: the output byte was registered in PH_DATA
                        sram_wr_en   = (store_phase == PH_WR);
                        sram_wr_addr = wr_addr_q;
                        sram_wr_data = wr_data_q;
                    end
                end else if (acc_first_write) begin
                    // === First K-tile without accumulation: write partial sum to ACC SRAM ===
                    acc_wr_en   = (store_phase == PH_WR);
                    acc_wr_addr = acc_addr_q;
                    acc_wr_data = acc_sel_q;
                end else begin
                    // === Middle or last K-tile: read-modify-write ACC SRAM ===
                    if (store_phase == PH_SEL) begin
                        // Select beat: issue ACC SRAM read (data valid in PH_SUM)
                        acc_rd_en   = 1'b1;
                        acc_rd_addr = acc_elem_addr;
                    end else if (store_phase == PH_WR || (store_phase == PH_WR2 && r_dtype)) begin
                        // Write beat(s): use the registered sum
                        if (acc_last_store) begin
                            if (r_dtype) begin
                                sram_wr_en   = 1'b1;
                                sram_wr_addr = wr_addr_q + {15'b0, store_byte};
                                sram_wr_data = store_byte ? fp16_q[15:8] : fp16_q[7:0];
                            end else begin
                                // Last K-tile INT8: the output byte was registered in PH_DATA
                                sram_wr_en   = 1'b1;
                                sram_wr_addr = wr_addr_q;
                                sram_wr_data = wr_data_q;
                            end
                        end else begin
                            // Middle K-tile: write the registered sum back to ACC SRAM
                            acc_wr_en   = 1'b1;
                            acc_wr_addr = acc_addr_q;
                            acc_wr_data = acc_sum_q;
                        end
                    end
                end
            end

            ST_DONE: begin
                done = 1'b1;
            end

            default: ;
        endcase
    end

    // =========================================================================
    // Sequential: command capture, tile setup, counters, buffer loading
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_src0        <= '0;
            r_src1        <= '0;
            r_dst         <= '0;
            r_M           <= '0;
            r_N           <= '0;
            r_K           <= '0;
            r_transpose_b <= 1'b0;
            r_do_requant  <= 1'b0;
            r_accumulate  <= 1'b0;
            r_acc_no_store <= 1'b0;
            r_scale       <= '0;
            r_shift       <= '0;
            r_dtype       <= 1'b0;
            m_eff         <= '0;
            n_eff         <= '0;
            k_eff         <= '0;
            m_tile_r      <= '0;
            n_tile_r      <= '0;
            k_tile_r      <= '0;
            m_tiles_r     <= '0;
            n_tiles_r     <= '0;
            k_tiles_r     <= '0;
            a_tile_base   <= '0;
            a_m_q <= '0;  a_n_q <= '0;  b_m_q <= '0;  b_n_q <= '0;  c_m_q <= '0;  c_n_q <= '0;
            s_k_q <= '0;  s_n_q <= '0;  n16_q <= '0;
            b_k_stride_q <= '0;  b_n_stride_q <= '0;  c_m_stride_q <= '0;  c_n_stride_q <= '0;
            b_tile_base   <= '0;
            c_tile_base   <= '0;
            store_phase   <= '0;
            acc_sel_q     <= '0;
            acc_sum_q     <= '0;
            rq_s01_q      <= '0;
            rq_s23_q      <= '0;
            rq_s45_q      <= '0;
            rq_s67_q      <= '0;
            rq_prod_q     <= '0;
            rq_lo_q       <= '0;
            rq_sh_hi_q    <= '0;
            acc_dq        <= '0;
            wr_data_q     <= '0;
            fp16_q        <= '0;
            wr_addr_q     <= '0;
            st_row_off_q  <= '0;
            acc_addr_q    <= '0;
            load_row      <= '0;
            load_col      <= '0;
            load_phase    <= '0;
            rd_q          <= '0;
            row_off_q     <= '0;
            col_off_q     <= '0;
            load_byte     <= 1'b0;
            store_byte    <= 1'b0;
            lo_byte       <= '0;
            stream_cnt    <= '0;
            stream_total  <= '0;
            store_row     <= '0;
            store_col     <= '0;
            for (int i = 0; i < ARRAY_M; i++)
                for (int j = 0; j < ARRAY_N; j++)
                    buf_a[i][j] <= '0;
            for (int i = 0; i < ARRAY_N; i++)
                for (int j = 0; j < ARRAY_N; j++)
                    buf_b[i][j] <= '0;
            for (int i = 0; i < ARRAY_M; i++)
                for (int j = 0; j < ARRAY_N; j++)
                    buf_a_fp16[i][j] <= '0;
            for (int i = 0; i < ARRAY_N; i++)
                for (int j = 0; j < ARRAY_N; j++)
                    buf_b_fp16[i][j] <= '0;
            for (int i = 0; i < ARRAY_M; i++) begin
                sa_a_col_q[i]      <= '0;
                sa_a_col_fp16_q[i] <= '0;
            end
            for (int j = 0; j < ARRAY_N; j++) begin
                sa_b_row_q[j]      <= '0;
                sa_b_row_fp16_q[j] <= '0;
            end
        end else begin
            case (state)
                ST_IDLE: begin
                    if (cmd_valid) begin
                        r_src0        <= cmd_src0;
                        r_src1        <= cmd_src1;
                        r_dst         <= cmd_dst;
                        r_M           <= cmd_M;
                        r_N           <= cmd_N;
                        r_K           <= cmd_K;
                        r_transpose_b <= cmd_flags[FLAG_TRANSPOSE_B];
                        r_do_requant  <= cmd_flags[FLAG_REQUANT];
                        r_accumulate   <= cmd_flags[FLAG_ACCUMULATE];
                        r_acc_no_store <= cmd_flags[FLAG_ACC_NO_STORE];
                        r_scale       <= cmd_imm[7:0];
                        r_shift       <= cmd_imm[15:8];
                        r_dtype       <= cmd_dtype;
                    end
                end

                ST_SETUP: begin
                    // Compute tile counts
                    m_tiles_r <= TILE_W'((r_M + 16'd15) >> 4);
                    n_tiles_r <= TILE_W'((r_N + 16'd15) >> 4);
                    k_tiles_r <= TILE_W'((r_K + 16'd15) >> 4);
                    // Reset tile counters
                    m_tile_r  <= '0;
                    n_tile_r  <= '0;
                    k_tile_r  <= '0;
                    // Tile-base strides and counter start values
                    s_k_q <= r_dtype ? {r_K[10:0], 5'b0} : {r_K[11:0], 4'b0};
                    s_n_q <= r_dtype ? {r_N[10:0], 5'b0} : {r_N[11:0], 4'b0};
                    n16_q <= r_dtype ? 16'd32 : 16'd16;
                    // All strides are shifts of the command registers; the
                    // counters below only add them, so no multiplier feeds an
                    // SRAM address.
                    b_k_stride_q <= r_transpose_b ? (r_dtype ? 16'd32 : 16'd16)
                                                 : (r_dtype ? {r_N[10:0], 5'b0} : {r_N[11:0], 4'b0});
                    b_n_stride_q <= r_transpose_b ? (r_dtype ? {r_K[10:0], 5'b0} : {r_K[11:0], 4'b0})
                                                 : (r_dtype ? 16'd32 : 16'd16);
                    // Output tile steps, as shifts of the command registers.
                    // INT8: 16 rows * N bytes per m tile, 16 bytes per n tile.
                    // FP16: twice that (2 bytes per element).  The strides are
                    // only added to running counters in ST_TILE_NEXT, never
                    // used in a multiply-into-sum expression (TNP-003 found a
                    // Vivado 2023.2 synthesis defect in that form).
                    c_m_stride_q <= r_dtype ? {r_N[10:0], 5'b0} : {r_N[11:0], 4'b0};
                    c_n_stride_q <= r_dtype ? 16'd32 : 16'd16;
                    a_m_q <= r_src0;      a_n_q <= r_src0;
                    b_m_q <= r_src1;      b_n_q <= r_src1;
                    c_m_q <= r_dst;       c_n_q <= r_dst;
                    a_tile_base <= r_src0;
                    b_tile_base <= r_src1;
                    c_tile_base <= r_dst;
                end

                ST_TILE_SETUP: begin
                    // Compute per-tile effective dimensions
                    begin
                        automatic logic [15:0] m_remain = r_M - 16'(m_tile_r) * 16'd16;
                        automatic logic [15:0] n_remain = r_N - 16'(n_tile_r) * 16'd16;
                        automatic logic [15:0] k_remain = r_K - 16'(k_tile_r) * 16'd16;
                        m_eff <= (m_remain < 16) ? m_remain[4:0] : 5'd16;
                        n_eff <= (n_remain < 16) ? n_remain[4:0] : 5'd16;
                        k_eff <= (k_remain < 16) ? k_remain[4:0] : 5'd16;
                    end

                    // Tile base addresses are running counters, maintained in
                    // ST_SETUP (start values) and ST_TILE_NEXT (increments).
                    // INT8 and FP16 both step the output tile base, so a GEMM
                    // with M > 16 or N > 16 writes C[m][n] to dst + m*N + n.
                    // Limits: up to 255 tiles per dimension (8-bit counters);
                    // the byte SRAM size bounds the real shapes (see TILE_W).

                    // Reset load/store counters
                    load_row    <= '0;
                    load_col    <= '0;
                    load_phase  <= 1'b0;
                    row_off_q   <= '0;
                    col_off_q   <= '0;
                    st_row_off_q <= '0;
                    load_byte   <= 1'b0;
                    lo_byte     <= '0;
                    stream_cnt  <= '0;
                    store_row   <= '0;
                    store_col   <= '0;
                    store_phase <= 1'b0;
                    store_byte  <= 1'b0;
                end

                ST_LOAD_A: begin
                    if (load_phase == LP_ISSUE) begin
                        // Read address is sampled at this edge; data is valid next cycle
                        load_phase <= LP_CAP;
                    end else if (load_phase == LP_CAP) begin
                        // Local capture register directly behind the SRAM output
                        rd_q       <= sram_rd_data;
                        load_phase <= LP_WRITE;
                    end else begin
                        // Buffer write: data comes from the local register
                        load_phase <= LP_ISSUE;
                        if (r_dtype) begin
                            // FP16: capture byte
                            if (!load_byte) begin
                                lo_byte   <= rd_q;
                                load_byte <= 1'b1;   // go back for high byte
                            end else begin
                                buf_a_fp16[load_row][load_col] <= signed'({rd_q, lo_byte});
                                load_byte <= 1'b0;
                                // advance element
                                if (load_col == k_eff - 5'd1) begin
                                    load_col <= '0;
                                    if (load_row == m_eff - 5'd1) begin
                                        load_row <= '0;
                                        load_col <= '0;
                                        row_off_q <= '0;   // A is complete, B starts at its first element
                                    end else begin
                                        load_row <= load_row + 5'd1;
                                        row_off_q <= row_off_q + k_stride;
                                    end
                                end else begin
                                    load_col <= load_col + 5'd1;
                                end
                            end
                        end else begin
                            // INT8
                            buf_a[load_row][load_col] <= signed'(rd_q);
                            if (load_col == k_eff - 5'd1) begin
                                load_col <= '0;
                                if (load_row == m_eff - 5'd1) begin
                                    load_row   <= '0;
                                    load_col   <= '0;
                                    row_off_q <= '0;   // A is complete, B starts at its first element
                                end else begin
                                    load_row <= load_row + 5'd1;
                                    row_off_q <= row_off_q + k_stride;
                                end
                            end else begin
                                load_col <= load_col + 5'd1;
                            end
                        end
                    end
                end

                ST_LOAD_B: begin
                    if (load_phase == LP_ISSUE) begin
                        // Read address is sampled at this edge; data is valid next cycle
                        load_phase <= LP_CAP;
                    end else if (load_phase == LP_CAP) begin
                        // Local capture register directly behind the SRAM output
                        rd_q       <= sram_rd_data;
                        load_phase <= LP_WRITE;
                    end else begin
                        // Buffer write: data comes from the local register
                        load_phase <= LP_ISSUE;
                        if (r_dtype) begin
                            // FP16: capture byte
                            if (!load_byte) begin
                                lo_byte   <= rd_q;
                                load_byte <= 1'b1;   // go back for high byte
                            end else begin
                                buf_b_fp16[load_row][load_col] <= signed'({rd_q, lo_byte});
                                load_byte <= 1'b0;
                                // advance element
                                if (load_col == n_eff - 5'd1) begin
                                    load_col <= '0;
                                    col_off_q <= '0;                       // transposed B: back to column 0
                                    if (load_row == k_eff - 5'd1) begin
                                        load_row <= '0;
                                        load_col <= '0;
                                    end else begin
                                        load_row <= load_row + 5'd1;
                                        row_off_q <= row_off_q + n_stride; // normal B: next row
                                    end
                                end else begin
                                    load_col <= load_col + 5'd1;
                                    col_off_q <= col_off_q + k_stride;     // transposed B: next column
                                end
                            end
                        end else begin
                            // INT8
                            buf_b[load_row][load_col] <= signed'(rd_q);
                            if (load_col == n_eff - 5'd1) begin
                                load_col <= '0;
                                col_off_q <= '0;                       // transposed B: back to column 0
                                if (load_row == k_eff - 5'd1) begin
                                    load_row <= '0;
                                    load_col <= '0;
                                end else begin
                                    load_row <= load_row + 5'd1;
                                    row_off_q <= row_off_q + n_stride; // normal B: next row
                                end
                            end else begin
                                load_col <= load_col + 5'd1;
                                col_off_q <= col_off_q + k_stride;     // transposed B: next column
                            end
                        end
                    end
                end

                ST_CLEAR: begin
                    stream_cnt   <= '0;
                    stream_total <= 6'(k_eff) + 6'(m_eff) + 6'(n_eff) - 6'd1;
                    // Stream vectors for stream_cnt = 0 (valid in the first ST_STREAM cycle)
                    for (int i = 0; i < ARRAY_M; i++) begin
                        automatic int idx_a = -i;
                        if (idx_a >= 0 && idx_a < int'(k_eff) && i < int'(m_eff)) begin
                            sa_a_col_q[i]      <= buf_a[i][idx_a[3:0]];
                            sa_a_col_fp16_q[i] <= buf_a_fp16[i][idx_a[3:0]];
                        end else begin
                            sa_a_col_q[i]      <= '0;
                            sa_a_col_fp16_q[i] <= '0;
                        end
                    end
                    for (int j = 0; j < ARRAY_N; j++) begin
                        automatic int idx_b = -j;
                        if (idx_b >= 0 && idx_b < int'(k_eff) && j < int'(n_eff)) begin
                            sa_b_row_q[j]      <= buf_b[idx_b[3:0]][j];
                            sa_b_row_fp16_q[j] <= buf_b_fp16[idx_b[3:0]][j];
                        end else begin
                            sa_b_row_q[j]      <= '0;
                            sa_b_row_fp16_q[j] <= '0;
                        end
                    end
                end

                ST_STREAM: begin
                    stream_cnt <= stream_cnt + 6'd1;
                    // Stream vectors for the next cycle (stream_cnt + 1)
                    for (int i = 0; i < ARRAY_M; i++) begin
                        automatic int idx_a = int'(stream_cnt) + 1 - i;
                        if (idx_a >= 0 && idx_a < int'(k_eff) && i < int'(m_eff)) begin
                            sa_a_col_q[i]      <= buf_a[i][idx_a[3:0]];
                            sa_a_col_fp16_q[i] <= buf_a_fp16[i][idx_a[3:0]];
                        end else begin
                            sa_a_col_q[i]      <= '0;
                            sa_a_col_fp16_q[i] <= '0;
                        end
                    end
                    for (int j = 0; j < ARRAY_N; j++) begin
                        automatic int idx_b = int'(stream_cnt) + 1 - j;
                        if (idx_b >= 0 && idx_b < int'(k_eff) && j < int'(n_eff)) begin
                            sa_b_row_q[j]      <= buf_b[idx_b[3:0]][j];
                            sa_b_row_fp16_q[j] <= buf_b_fp16[idx_b[3:0]][j];
                        end else begin
                            sa_b_row_q[j]      <= '0;
                            sa_b_row_fp16_q[j] <= '0;
                        end
                    end
                end

                ST_STORE: begin
                    if (!use_acc && r_dtype) begin
                        // FP16 single K-tile: 2 bytes per element (unchanged flow)
                        if (!store_byte) begin
                            store_byte <= 1'b1;
                        end else begin
                            store_byte <= 1'b0;
                            if (store_col == n_eff - 5'd1) begin
                                store_col <= '0;
                                store_row <= store_row + 5'd1;
                                st_row_off_q <= st_row_off_q + c_row_stride;
                            end else begin
                                store_col <= store_col + 5'd1;
                            end
                        end
                    end else begin
                        // Pipelined store.  Byte-SRAM writes run
                        //   PH_SEL -> [PH_SUM] -> PH_PROD -> [PH_RQ1 -> PH_RQ2] -> PH_DATA -> PH_WR [-> PH_WR2]
                        // (PH_SUM only for the multi-K read-modify-write, PH_RQ1/PH_RQ2 only
                        // with requantization, PH_WR2 only for
                        // the FP16 last tile); ACC-SRAM writes go PH_SEL [-> PH_SUM] -> PH_WR.
                        if (store_phase == PH_SEL) begin
                            // Select beat: register the accumulator element (256:1
                            // mux ends here) together with its write addresses.
                            acc_sel_q  <= sa_acc[store_row[3:0]][store_col[3:0]];
                            acc_addr_q <= acc_elem_addr;
                            // st_row_off_q tracks store_row * C row stride (a running
                            // counter), so the store address has no multiplier.
                            if (r_dtype)
                                wr_addr_q <= c_tile_base + st_row_off_q + ({11'b0, store_col} << 1);
                            else
                                wr_addr_q <= c_tile_base + st_row_off_q + {11'b0, store_col};
                            if (acc_needs_read)
                                store_phase <= PH_SUM;   // ACC read data is valid next cycle
                            else if (use_acc)
                                store_phase <= PH_WR;    // first tile without accumulation: sum goes to the ACC SRAM
                            else
                                store_phase <= PH_PROD;
                        end else if (store_phase == PH_SUM) begin
                            // Sum beat: register partial sum
                            acc_sum_q   <= acc_rd_data + acc_sel_q;
                            // the last tile stores unless told to keep the sum in the ACC SRAM
                            store_phase <= acc_last_store ? PH_PROD : PH_WR;
                        end else if (store_phase == PH_PROD) begin
                            // Product beat, stage 1: the four pair sums of acc * scale
                            if (acc_needs_read) begin
                                acc_dq <= acc_sum_q;
                                rq_s01_q <= rq_pair(acc_sum_q, r_scale[1:0], 0);
                                rq_s23_q <= rq_pair(acc_sum_q, r_scale[3:2], 2);
                                rq_s45_q <= rq_pair(acc_sum_q, r_scale[5:4], 4);
                                rq_s67_q <= rq_pair(acc_sum_q, r_scale[7:6], 6);
                            end else begin
                                acc_dq <= acc_sel_q;
                                rq_s01_q <= rq_pair(acc_sel_q, r_scale[1:0], 0);
                                rq_s23_q <= rq_pair(acc_sel_q, r_scale[3:2], 2);
                                rq_s45_q <= rq_pair(acc_sel_q, r_scale[5:4], 4);
                                rq_s67_q <= rq_pair(acc_sel_q, r_scale[7:6], 6);
                            end
                            // Requantize uses three more register stages (PH_RQ1,
                            // PH_RQ2, PH_DATA); the saturate-only path keeps its
                            // original beat count.
                            store_phase <= r_do_requant ? PH_RQ1 : PH_DATA;
                        end else if (store_phase == PH_RQ1) begin
                            // stage 2: the product, sign-extended to 64 bits
                            rq_prod_q  <= 64'((rq_s01_q + rq_s23_q) + (rq_s45_q + rq_s67_q));
                            store_phase <= PH_RQ2;
                        end else if (store_phase == PH_RQ2) begin
                            // stage 3: round to nearest and shift by shift[3:0]
                            rq_lo_q    <= requant_stage1(rq_prod_q, r_shift);
                            rq_sh_hi_q <= {r_shift[7:4], 4'b0};
                            store_phase <= PH_DATA;
                        end else if (store_phase == PH_DATA) begin
                            // Data beat: shift + saturate (or saturate only) and the FP16
                            // conversion of the element both end at registers here.
                            wr_data_q  <= r_do_requant ? requant_stage2(rq_lo_q, rq_sh_hi_q) : saturate_i8(acc_dq);
                            fp16_q     <= fp32_to_fp16(acc_dq);
                            store_phase <= PH_WR;
                        end else begin
                            // Write beat(s)
                            if (acc_last_store && r_dtype && store_phase == PH_WR) begin
                                // FP16 last K-tile: low byte written, high byte next
                                store_byte  <= 1'b1;
                                store_phase <= PH_WR2;
                            end else begin
                                store_byte  <= 1'b0;
                                store_phase <= PH_SEL;
                                // advance to the next element
                                if (store_col == n_eff - 5'd1) begin
                                    store_col <= '0;
                                    store_row <= store_row + 5'd1;
                                    st_row_off_q <= st_row_off_q + c_row_stride;
                                end else begin
                                    store_col <= store_col + 5'd1;
                                end
                            end
                        end
                    end
                end

                ST_TILE_NEXT: begin
                    // Advance tile counters: inner=k, middle=n, outer=m.
                    // The tile bases follow the same order with plain additions
                    // (see the counter description near the declarations).
                    if (k_tile_r < k_tiles_r - TILE_W'(1)) begin
                        k_tile_r <= k_tile_r + TILE_W'(1);
                        // A: k term is k*16 (x2 in FP16); B depends on the layout
                        a_tile_base <= a_tile_base + n16_q;
                        b_tile_base <= b_tile_base + b_k_stride_q;
                    end else begin
                        k_tile_r <= '0;
                        if (n_tile_r < n_tiles_r - TILE_W'(1)) begin
                            n_tile_r <= n_tile_r + TILE_W'(1);
                            // k index restarts: reload the k = 0 values
                            b_n_q      <= b_n_q + b_n_stride_q;
                            b_tile_base <= b_n_q + b_n_stride_q;
                            c_n_q      <= c_n_q + c_n_stride_q;
                            c_tile_base <= c_n_q + c_n_stride_q;
                            a_tile_base <= a_n_q;
                        end else begin
                            n_tile_r <= '0;
                            if (m_tile_r < m_tiles_r - TILE_W'(1)) begin
                                m_tile_r <= m_tile_r + TILE_W'(1);
                                // k and n indices restart
                                a_m_q       <= a_m_q + s_k_q;
                                a_n_q       <= a_m_q + s_k_q;
                                a_tile_base <= a_m_q + s_k_q;
                                b_n_q       <= b_m_q;
                                b_tile_base <= b_m_q;
                                c_m_q       <= c_m_q + c_m_stride_q;
                                c_n_q       <= c_m_q + c_m_stride_q;
                                c_tile_base <= c_m_q + c_m_stride_q;
                            end
                        end
                    end
                end

                default: ;
            endcase
        end
    end

    // =========================================================================
    // Registered array controls.  sa_en_q / sa_clear_q are asserted for exactly
    // the cycles the FSM spends in ST_STREAM / ST_CLEAR, same as a combinational
    // decode of `state`, but driven by a flop instead of the state register.
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sa_en_q    <= 1'b0;
            sa_clear_q <= 1'b0;
        end else begin
            sa_en_q    <= (state_next == ST_STREAM);
            sa_clear_q <= (state_next == ST_CLEAR);
        end
    end

endmodule

`default_nettype wire
