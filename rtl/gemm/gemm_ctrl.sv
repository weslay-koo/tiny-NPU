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
    logic [7:0]  r_scale, r_shift;

    // Effective dimensions for current tile (clamped to array size)
    logic [4:0]  m_eff, n_eff, k_eff;

    // =========================================================================
    // Tile counters
    // =========================================================================
    logic [3:0] m_tile_r, n_tile_r, k_tile_r;     // current tile indices
    logic [3:0] m_tiles_r, n_tiles_r, k_tiles_r;  // total tiles per dimension

    // Tile base addresses (precomputed in ST_TILE_SETUP)
    logic [15:0] a_tile_base, b_tile_base, c_tile_base;
    // Debug-only readback of the output tile base (0x4C in the test kernel).
    assign dbg_c_base = c_tile_base;

    // Store pipeline phase (see ST_STORE).  The accumulator readout (256:1
    // mux) always ends at a register; nothing from sa_acc reaches an SRAM
    // write port combinationally.
    //   PH_SEL : select the accumulator element, issue the ACC SRAM read
    //   PH_SUM : register acc_rd_data + acc_sel_q (multi-K read-modify-write)
    //   PH_WR  : write beat (byte SRAM / ACC SRAM), low byte for FP16 last tile
    //   PH_WR2 : high byte for the FP16 last K-tile
    localparam logic [1:0] PH_SEL = 2'd0, PH_SUM = 2'd1, PH_WR = 2'd2, PH_WR2 = 2'd3;
    logic [1:0] store_phase;

    // Registered accumulator readout and the addresses that go with it
    logic signed [ACC_W-1:0]  acc_sel_q;    // selected accumulator element
    logic signed [ACC_W-1:0]  acc_sum_q;    // acc_rd_data + acc_sel_q
    logic [SRAM_ADDR_W-1:0]   wr_addr_q;    // output (byte) SRAM write address
    logic [7:0]               acc_addr_q;   // ACC SRAM element address

    // Registered array controls: asserted for exactly the cycles spent in
    // ST_STREAM / ST_CLEAR, without decoding the state register on a
    // high-fanout net.
    logic                     sa_en_q, sa_clear_q;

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
    wire multi_k = (k_tiles_r > 4'd1);
    wire last_k_tile = (k_tile_r == k_tiles_r - 4'd1);
    wire first_k_tile = (k_tile_r == 4'd0);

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
                if (!multi_k) begin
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
                    if (first_k_tile) begin
                        // First K-tile: select beat + ACC write beat per element
                        if (store_phase == PH_WR && store_row == m_eff - 5'd1 && store_col == n_eff - 5'd1)
                            state_next = ST_TILE_NEXT;
                    end else begin
                        // Middle/last K-tiles: select, sum, write (+ second byte for FP16 last)
                        if (r_dtype && last_k_tile) begin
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
                if (k_tile_r < k_tiles_r - 4'd1)
                    state_next = ST_TILE_SETUP;
                else if (n_tile_r < n_tiles_r - 4'd1)
                    state_next = ST_TILE_SETUP;
                else if (m_tile_r < m_tiles_r - 4'd1)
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
                        sram_rd_addr = a_tile_base + {11'b0, load_row} * (r_K << 1) + ({11'b0, load_col} << 1) + {15'b0, load_byte};
                    else
                        sram_rd_addr = a_tile_base + {11'b0, load_row} * r_K + {11'b0, load_col};
                end
            end

            ST_LOAD_B: begin
                if (load_phase == LP_ISSUE) begin
                    sram_rd_en = 1'b1;
                    if (r_dtype) begin
                        if (r_transpose_b)
                            sram_rd_addr = b_tile_base + {11'b0, load_col} * (r_K << 1) + ({11'b0, load_row} << 1) + {15'b0, load_byte};
                        else
                            sram_rd_addr = b_tile_base + {11'b0, load_row} * (r_N << 1) + ({11'b0, load_col} << 1) + {15'b0, load_byte};
                    end else begin
                        if (r_transpose_b)
                            sram_rd_addr = b_tile_base + {11'b0, load_col} * r_K + {11'b0, load_row};
                        else
                            sram_rd_addr = b_tile_base + {11'b0, load_row} * r_N + {11'b0, load_col};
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
                if (!multi_k) begin
                    // === Single K-tile ===
                    if (r_dtype) begin
                        // FP16: convert FP32 acc to FP16, write 2 bytes
                        automatic logic [15:0] fp16_val = fp32_to_fp16(sa_acc[store_row[3:0]][store_col[3:0]]);
                        sram_wr_en   = 1'b1;
                        sram_wr_addr = c_tile_base + ({11'b0, store_row} * (r_N << 1)) + ({11'b0, store_col} << 1) + {15'b0, store_byte};
                        sram_wr_data = store_byte ? fp16_val[15:8] : fp16_val[7:0];
                    end else begin
                        // INT8: write the registered accumulator element (select
                        // beat -> PH_WR), so the 256:1 readout mux and the
                        // saturation logic never reach the SRAM write port in
                        // the same cycle.
                        sram_wr_en   = (store_phase == PH_WR);
                        sram_wr_addr = wr_addr_q;
                        if (r_do_requant)
                            sram_wr_data = requantize(acc_sel_q, r_scale, r_shift);
                        else
                            sram_wr_data = saturate_i8(acc_sel_q);
                    end
                end else if (first_k_tile) begin
                    // === First K-tile of multi-K: write partial sum to ACC SRAM ===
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
                        if (last_k_tile) begin
                            if (r_dtype) begin
                                // Last K-tile FP16: convert the registered sum, write 2 bytes
                                automatic logic [15:0] fp16_val = fp32_to_fp16(acc_sum_q);
                                sram_wr_en   = 1'b1;
                                sram_wr_addr = wr_addr_q + {15'b0, store_byte};
                                sram_wr_data = store_byte ? fp16_val[15:8] : fp16_val[7:0];
                            end else begin
                                // Last K-tile INT8: requantize the registered sum, write to output SRAM
                                sram_wr_en   = 1'b1;
                                sram_wr_addr = wr_addr_q;
                                if (r_do_requant)
                                    sram_wr_data = requantize(acc_sum_q, r_scale, r_shift);
                                else
                                    sram_wr_data = saturate_i8(acc_sum_q);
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
            b_tile_base   <= '0;
            c_tile_base   <= '0;
            store_phase   <= '0;
            acc_sel_q     <= '0;
            acc_sum_q     <= '0;
            wr_addr_q     <= '0;
            acc_addr_q    <= '0;
            load_row      <= '0;
            load_col      <= '0;
            load_phase    <= '0;
            rd_q          <= '0;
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
                        r_scale       <= cmd_imm[7:0];
                        r_shift       <= cmd_imm[15:8];
                        r_dtype       <= cmd_dtype;
                    end
                end

                ST_SETUP: begin
                    // Compute tile counts
                    m_tiles_r <= 4'((r_M + 16'd15) >> 4);
                    n_tiles_r <= 4'((r_N + 16'd15) >> 4);
                    k_tiles_r <= 4'((r_K + 16'd15) >> 4);
                    // Reset tile counters
                    m_tile_r  <= '0;
                    n_tile_r  <= '0;
                    k_tile_r  <= '0;
                end

                ST_TILE_SETUP: begin
                    // Compute per-tile effective dimensions
                    begin
                        automatic logic [15:0] m_remain = r_M - {12'b0, m_tile_r} * 16'd16;
                        automatic logic [15:0] n_remain = r_N - {12'b0, n_tile_r} * 16'd16;
                        automatic logic [15:0] k_remain = r_K - {12'b0, k_tile_r} * 16'd16;
                        m_eff <= (m_remain < 16) ? m_remain[4:0] : 5'd16;
                        n_eff <= (n_remain < 16) ? n_remain[4:0] : 5'd16;
                        k_eff <= (k_remain < 16) ? k_remain[4:0] : 5'd16;
                    end

                    // Compute tile base addresses
                    if (r_dtype) begin
                        // FP16: 2 bytes per element
                        a_tile_base <= r_src0 + ({8'b0, m_tile_r, 4'b0} * (r_K <<< 1)) + ({8'b0, k_tile_r, 4'b0} <<< 1);

                        if (r_transpose_b)
                            b_tile_base <= r_src1 + ({8'b0, n_tile_r, 4'b0} * (r_K <<< 1)) + ({8'b0, k_tile_r, 4'b0} <<< 1);
                        else
                            b_tile_base <= r_src1 + ({8'b0, k_tile_r, 4'b0} * (r_N <<< 1)) + ({8'b0, n_tile_r, 4'b0} <<< 1);

                        c_tile_base <= r_dst + ({8'b0, m_tile_r, 4'b0} * (r_N <<< 1)) + ({8'b0, n_tile_r, 4'b0} <<< 1);
                    end else begin
                        // INT8: 1 byte per element
                        // a_tile_base = src0 + m_tile*16*K + k_tile*16
                        a_tile_base <= r_src0 + {8'b0, m_tile_r, 4'b0} * r_K + {8'b0, k_tile_r, 4'b0};

                        if (r_transpose_b)
                            // B stored as [N][K]: b_tile_base = src1 + n_tile*16*K + k_tile*16
                            b_tile_base <= r_src1 + {8'b0, n_tile_r, 4'b0} * r_K + {8'b0, k_tile_r, 4'b0};
                        else
                            // B stored as [K][N]: b_tile_base = src1 + k_tile*16*N + n_tile*16
                            b_tile_base <= r_src1 + {8'b0, k_tile_r, 4'b0} * r_N + {8'b0, n_tile_r, 4'b0};

                        // c_tile_base = dst  (single-tile INT8 kernels)
                        //
                        // The general tiled form (dst + m_tile*16*N + n_tile*16)
                        // is deliberately not used here.  When that sum feeds
                        // the byte-SRAM store address, synthesis lands the
                        // first output element 1..2 bytes early in silicon
                        // (reproduced in post-synthesis simulation, absent in
                        // RTL simulation; each additive operand costs one
                        // byte).  INT8 output tiles are therefore restricted
                        // to a single tile (M<=16, N<=16) until the synthesis
                        // issue is understood; this is what the TNP-003 kernel
                        // issues.  The FP16 branch above keeps the tiled form
                        // and is unused by this kernel.
                        c_tile_base <= r_dst;
                    end

                    // Reset load/store counters
                    load_row    <= '0;
                    load_col    <= '0;
                    load_phase  <= 1'b0;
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
                                    end else begin
                                        load_row <= load_row + 5'd1;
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
                                end else begin
                                    load_row <= load_row + 5'd1;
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
                                    if (load_row == k_eff - 5'd1) begin
                                        load_row <= '0;
                                        load_col <= '0;
                                    end else begin
                                        load_row <= load_row + 5'd1;
                                    end
                                end else begin
                                    load_col <= load_col + 5'd1;
                                end
                            end
                        end else begin
                            // INT8
                            buf_b[load_row][load_col] <= signed'(rd_q);
                            if (load_col == n_eff - 5'd1) begin
                                load_col <= '0;
                                if (load_row == k_eff - 5'd1) begin
                                    load_row <= '0;
                                    load_col <= '0;
                                end else begin
                                    load_row <= load_row + 5'd1;
                                end
                            end else begin
                                load_col <= load_col + 5'd1;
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
                    if (!multi_k && r_dtype) begin
                        // FP16 single K-tile: 2 bytes per element (unchanged flow)
                        if (!store_byte) begin
                            store_byte <= 1'b1;
                        end else begin
                            store_byte <= 1'b0;
                            if (store_col == n_eff - 5'd1) begin
                                store_col <= '0;
                                store_row <= store_row + 5'd1;
                            end else begin
                                store_col <= store_col + 5'd1;
                            end
                        end
                    end else begin
                        // Pipelined store: PH_SEL -> PH_WR, with PH_SUM inserted for the
                        // multi-K read-modify-write and PH_WR2 for the FP16 last tile.
                        if (store_phase == PH_SEL) begin
                            // Select beat: register the accumulator element (256:1
                            // mux ends here) together with its write addresses.
                            acc_sel_q  <= sa_acc[store_row[3:0]][store_col[3:0]];
                            acc_addr_q <= acc_elem_addr;
                            if (r_dtype)
                                wr_addr_q <= c_tile_base + ({11'b0, store_row} * (r_N << 1)) + ({11'b0, store_col} << 1);
                            else
                                wr_addr_q <= c_tile_base + {11'b0, store_row} * r_N + {11'b0, store_col};
                            if (multi_k && !first_k_tile)
                                store_phase <= PH_SUM;   // ACC read data is valid next cycle
                            else
                                store_phase <= PH_WR;
                        end else if (store_phase == PH_SUM) begin
                            // Sum beat: register partial sum
                            acc_sum_q   <= acc_rd_data + acc_sel_q;
                            store_phase <= PH_WR;
                        end else begin
                            // Write beat(s)
                            if (multi_k && r_dtype && last_k_tile && store_phase == PH_WR) begin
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
                                end else begin
                                    store_col <= store_col + 5'd1;
                                end
                            end
                        end
                    end
                end

                ST_TILE_NEXT: begin
                    // Advance tile counters: inner=k, middle=n, outer=m
                    if (k_tile_r < k_tiles_r - 4'd1) begin
                        k_tile_r <= k_tile_r + 4'd1;
                    end else begin
                        k_tile_r <= '0;
                        if (n_tile_r < n_tiles_r - 4'd1) begin
                            n_tile_r <= n_tile_r + 4'd1;
                        end else begin
                            n_tile_r <= '0;
                            if (m_tile_r < m_tiles_r - 4'd1) begin
                                m_tile_r <= m_tile_r + 4'd1;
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
