// =============================================================================
// vec_engine.sv - Vector / element-wise ALU engine
// Operations: ADD, MUL, SCALE_SHIFT, CLAMP (one element per cycle)
// =============================================================================
import npu_pkg::*;
import fixed_pkg::*;

module vec_engine (
    input  logic                clk,
    input  logic                rst_n,

    // Command interface
    input  logic                cmd_valid,
    output logic                cmd_ready,
    input  logic [1:0]          opcode,       // 0=ADD 1=MUL 2=SCALE_SHIFT 3=CLAMP
    input  logic [15:0]         length,       // number of elements
    input  logic [15:0]         src0_base,
    input  logic [15:0]         src1_base,
    input  logic [15:0]         dst_base,
    input  logic [7:0]          scale,        // for SCALE_SHIFT
    input  logic [7:0]          shift,        // for SCALE_SHIFT

    // COPY2D mode (flags[2] = 1)
    input  logic                copy2d_mode,  // flags[2]
    input  logic [15:0]         cmd_M,        // number of rows (from instr.M)
    input  logic [15:0]         cmd_K,        // src stride   (from instr.K)
    input  logic [15:0]         cmd_imm,      // dst stride   (from instr.imm)

    // SRAM read port 0 (src0)
    output logic                sram_rd0_en,
    output logic [15:0]         sram_rd0_addr,
    input  logic [DATA_W-1:0]   sram_rd0_data,

    // SRAM read port 1 (src1)
    output logic                sram_rd1_en,
    output logic [15:0]         sram_rd1_addr,
    input  logic [DATA_W-1:0]   sram_rd1_data,

    // SRAM write port (dst)
    output logic                sram_wr_en,
    output logic [15:0]         sram_wr_addr,
    output logic [DATA_W-1:0]   sram_wr_data,

    // Status
    output logic                busy,
    output logic                done
);

    // Opcode encoding
    localparam logic [1:0] OP_ADD         = 2'd0;
    localparam logic [1:0] OP_MUL         = 2'd1;
    localparam logic [1:0] OP_SCALE_SHIFT = 2'd2;
    localparam logic [1:0] OP_CLAMP       = 2'd3;

    // FSM states
    typedef enum logic [2:0] {S_IDLE, S_READ, S_WAIT, S_WAIT2, S_PROCESS, S_RESULT, S_WRITE, S_DONE} state_t;
    state_t state, state_nxt;

    // Registers
    logic [1:0]  r_opcode;
    logic [15:0] r_length, r_src0_base, r_src1_base, r_dst_base;
    logic [7:0]  r_scale, r_shift;
    logic [15:0] r_idx;
    logic signed [DATA_W-1:0] p_src0, p_src1;

    // COPY2D registers
    logic        r_copy2d;
    logic [15:0] r_rows, r_cols;          // M rows, N cols (N = length)
    logic [15:0] r_src_stride, r_dst_stride;
    logic [15:0] r_row_idx, r_col_idx;

    // ----------------------------------------------------------------
    // FSM transition
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) state <= S_IDLE;
        else        state <= state_nxt;

    // COPY2D completion: last row and last column
    logic copy2d_last;
    assign copy2d_last = (r_row_idx == r_rows - 16'd1) && (r_col_idx == r_cols - 16'd1);

    always_comb begin
        state_nxt = state;
        case (state)
            S_IDLE:    if (cmd_valid) state_nxt = S_READ;
            S_READ:    state_nxt = S_WAIT;     // request on the SRAM
            S_WAIT:    state_nxt = S_WAIT2;    // data valid next cycle
            S_WAIT2:   state_nxt = S_PROCESS;  // compute the result (one multiply)
            S_PROCESS: state_nxt = S_RESULT;    // issue the write from the registered result
            S_RESULT:  state_nxt = S_WRITE;     // write on the SRAM next cycle
            S_WRITE: begin
                if (r_copy2d)
                    state_nxt = copy2d_last ? S_DONE : S_READ;
                else
                    state_nxt = (r_idx == r_length - 16'd1) ? S_DONE : S_READ;
            end
            S_DONE:    state_nxt = S_IDLE;
            default:   state_nxt = S_IDLE;
        endcase
    end

    // ----------------------------------------------------------------
    // Command capture
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_opcode     <= '0;
            r_length     <= '0;
            r_src0_base  <= '0;
            r_src1_base  <= '0;
            r_dst_base   <= '0;
            r_scale      <= '0;
            r_shift      <= '0;
            r_copy2d     <= '0;
            r_rows       <= '0;
            r_cols       <= '0;
            r_src_stride <= '0;
            r_dst_stride <= '0;
        end else if (state == S_IDLE && cmd_valid) begin
            r_opcode     <= opcode;
            r_length     <= length;
            r_src0_base  <= src0_base;
            r_src1_base  <= src1_base;
            r_dst_base   <= dst_base;
            r_scale      <= scale;
            r_shift      <= shift;
            r_copy2d     <= copy2d_mode;
            r_rows       <= cmd_M;          // number of rows
            r_cols       <= length;         // number of columns = length field
            r_src_stride <= cmd_K;          // source row stride
            r_dst_stride <= cmd_imm;        // destination row stride
        end
    end

    // ----------------------------------------------------------------
    // Element index counter (flat mode)
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n)
            r_idx <= '0;
        else if (state == S_IDLE && cmd_valid)
            r_idx <= '0;
        else if (state == S_WRITE && state_nxt == S_READ && !r_copy2d)
            r_idx <= r_idx + 16'd1;

    // ----------------------------------------------------------------
    // COPY2D row/col index counters
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_row_idx <= '0;
            r_col_idx <= '0;
        end else if (state == S_IDLE && cmd_valid) begin
            r_row_idx <= '0;
            r_col_idx <= '0;
        end else if (state == S_WRITE && state_nxt == S_READ && r_copy2d) begin
            if (r_col_idx == r_cols - 16'd1) begin
                r_col_idx <= '0;
                r_row_idx <= r_row_idx + 16'd1;
            end else begin
                r_col_idx <= r_col_idx + 16'd1;
            end
        end
    end

    // ----------------------------------------------------------------
    // Latch read data (available one cycle after read enable)
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (state == S_WAIT2) begin
            p_src0 <= signed'(sram_rd0_data);
            p_src1 <= signed'(sram_rd1_data);
        end
    end

    // ----------------------------------------------------------------
    // SRAM read addresses - issued during S_READ
    // ----------------------------------------------------------------
    // ----------------------------------------------------------------
    // ALU - combinational result, issued into the write register in S_PROCESS
    // ----------------------------------------------------------------
    logic signed [15:0] add_res;
    logic signed [15:0] mul_raw;
    logic signed [31:0] scale_raw;
    logic signed [15:0] scale_shifted;
    logic signed [15:0] mul_round;
    logic signed [7:0]  result;
    logic signed [7:0]  r_result_q;   // ALU result registered before the write issue
    logic [15:0]        r_wr_addr_q;  // write address (stride multiply) registered in S_PROCESS

    always_comb begin
        // Widen for intermediate precision
        add_res       = 16'(signed'(p_src0)) + 16'(signed'(p_src1));
        mul_raw       = 16'(signed'(p_src0)) * 16'(signed'(p_src1));
        scale_raw     = 32'(signed'(p_src0)) * 32'(signed'({1'b0, r_scale}));

        // MUL requantize: >>7 with rounding
        mul_round = (mul_raw + 16'sd64) >>> 7;

        case (r_opcode)
            OP_ADD: begin
                if (add_res > 16'sd127)        result = 8'sd127;
                else if (add_res < -16'sd128)  result = -8'sd128;
                else                           result = add_res[7:0];
            end
            OP_MUL: begin
                if (mul_round > 16'sd127)       result = 8'sd127;
                else if (mul_round < -16'sd128) result = -8'sd128;
                else                            result = mul_round[7:0];
            end
            OP_SCALE_SHIFT: result = '0;   // handled by the registered-product path (r_scale_result)
            OP_CLAMP: begin
                result = p_src0;  // identity clamp for int8
            end
            default: result = '0;
        endcase
    end

    // The ALU result is registered in S_PROCESS so that the multiply / shift /
    // clamp cone never feeds the port registers directly.
    // SCALE_SHIFT is split over two cycles: the multiply is registered in
    // S_PROCESS (DSP only), the barrel shift and clamp happen in S_RESULT
    // together with the write issue.
    logic signed [31:0] r_scale_raw_q;
    logic signed [7:0]  r_scale_result;
    always_ff @(posedge clk) begin
        if (state == S_PROCESS) begin
            r_result_q    <= result;
            r_scale_raw_q <= scale_raw;
            r_wr_addr_q   <= r_copy2d ? (r_dst_base + r_row_idx * r_dst_stride + r_col_idx)
                                      : (r_dst_base + r_idx);
        end
    end
    always_comb begin
        scale_shifted = 16'(r_scale_raw_q >>> r_shift);
        if (scale_shifted > 16'sd127)       r_scale_result = 8'sd127;
        else if (scale_shifted < -16'sd128) r_scale_result = -8'sd128;
        else                                r_scale_result = scale_shifted[7:0];
    end

    // SRAM port outputs are registered: reads are issued in S_READ and are
    // on the SRAM in S_WAIT (data valid in S_WAIT2); the write is issued in
    // S_RESULT from the registered result and is on the SRAM in S_WRITE.  No
    // engine logic (stride multiplies, result adder) sits on the shared SRAM
    // port pins.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_rd0_en   <= 1'b0;
            sram_rd0_addr <= '0;
            sram_rd1_en   <= 1'b0;
            sram_rd1_addr <= '0;
            sram_wr_en    <= 1'b0;
            sram_wr_addr  <= '0;
            sram_wr_data  <= '0;
        end else begin
            sram_rd0_en <= 1'b0;
            sram_rd1_en <= 1'b0;
            sram_wr_en  <= 1'b0;
            if (state == S_READ) begin
                sram_rd0_en   <= 1'b1;
                sram_rd0_addr <= r_copy2d ? (r_src0_base + r_row_idx * r_src_stride + r_col_idx)
                                          : (r_src0_base + r_idx);
                sram_rd1_en   <= !r_copy2d && (r_opcode == OP_ADD || r_opcode == OP_MUL);
                sram_rd1_addr <= r_src1_base + r_idx;
            end
            if (state == S_RESULT) begin
                sram_wr_en   <= 1'b1;
                sram_wr_addr <= r_wr_addr_q;
                sram_wr_data <= r_copy2d ? p_src0[DATA_W-1:0]
                               : (r_opcode == OP_SCALE_SHIFT) ? r_scale_result : r_result_q;
            end
        end
    end

    // ----------------------------------------------------------------
    // Handshake and status
    // ----------------------------------------------------------------
    assign cmd_ready = (state == S_IDLE);
    assign busy      = (state != S_IDLE);
    assign done      = (state == S_DONE);

endmodule
