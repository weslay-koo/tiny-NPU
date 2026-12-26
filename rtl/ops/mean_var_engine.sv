// =============================================================================
// mean_var_engine.sv - mean and variance of one int8 row (for layernorm)
//
// Fixed reference (TNP-018, legacy INT8 LayerNorm):
//   sum_s  = sum(x)        (signed)
//   sum_sq = sum(x * x)    (unsigned)
//   mean   = trunc0((sum_s * 256) / N)          signed Q8.8 (magnitude divided)
//   eq     = floor((sum_sq * 256) / N)          unsigned Q8.8  = E[x^2]
//   var    = max(0, (eq << 8) - mean * mean)    unsigned Q16.16
// The two quotients come from a restoring shift-subtract divider (one dividend
// bit per cycle); the previous RTL subtracted the divisor once per cycle for
// 32 cycles, which saturates for every realistic input.
// =============================================================================
`timescale 1ns/1ps

module mean_var_engine (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               start,        // pulse: begin computation
    input  logic [15:0]        length,       // number of elements in the vector
    input  logic               din_valid,
    input  logic signed [7:0]  din,          // signed int8 input elements
    input  logic               din_last,     // last element flag
    output logic signed [15:0] mean_out,     // Q8.8 fixed-point mean
    output logic [31:0]        var_out,      // unsigned variance (Q16.16)
    output logic               result_valid
);
    typedef enum logic [2:0] {
        S_IDLE,
        S_ACCUM,       // accumulating sum and sum_sq
        S_ACCUM_LAST,  // last element registered, dividends prepared next cycle
        S_DIVIDE,      // mean (phase 0), then eq (phase 1): 48 bits each
        S_VARIANCE,    // var = max(0, (eq << 8) - mean^2)
        S_DONE
    } state_t;

    state_t state, state_nxt;

    logic [15:0] r_length;
    logic [6:0]  div_count;
    logic [47:0] div_remainder;
    logic [47:0] div_quotient;
    logic [47:0] div_dividend;
    logic        div_phase;

    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) state <= S_IDLE;
        else        state <= state_nxt;

    always_comb begin
        state_nxt = state;
        case (state)
            S_IDLE:       if (start) state_nxt = S_ACCUM;
            S_ACCUM:      if (din_valid && din_last) state_nxt = S_ACCUM_LAST;
            S_ACCUM_LAST: state_nxt = S_DIVIDE;
            S_DIVIDE:     if (div_count == 7'd0 && div_phase) state_nxt = S_VARIANCE;
            S_VARIANCE:   state_nxt = S_DONE;
            S_DONE:       state_nxt = S_IDLE;
            default:      state_nxt = S_IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) r_length <= '0;
        else if (start) r_length <= length;
    end

    // ------------------------------------------------------------------
    // Element pipeline: the byte is registered first so the square /
    // accumulate / dividend cones start at a register (identical values).
    // ------------------------------------------------------------------
    logic signed [15:0] din_ext;
    logic        [15:0] din_sq;
    assign din_ext = 16'(signed'(din));
    assign din_sq  = 16'(din) * 16'(din);

    logic               r_dv_d, r_last_d;
    logic signed [15:0] r_din_ext_q;
    logic        [15:0] r_din_sq_q;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_dv_d      <= 1'b0;
            r_last_d    <= 1'b0;
            r_din_ext_q <= '0;
            r_din_sq_q  <= '0;
        end else begin
            r_dv_d      <= (state == S_ACCUM) && din_valid;
            r_last_d    <= din_last;
            r_din_ext_q <= din_ext;
            r_din_sq_q  <= din_sq;
        end
    end

    // ------------------------------------------------------------------
    // Accumulators
    // ------------------------------------------------------------------
    logic signed [31:0] r_sum;
    logic        [47:0] r_sum_sq;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_sum    <= '0;
            r_sum_sq <= '0;
        end else if (start) begin
            r_sum    <= '0;
            r_sum_sq <= '0;
        end else if (r_dv_d) begin
            r_sum    <= r_sum + 32'(r_din_ext_q);
            r_sum_sq <= r_sum_sq + 48'(r_din_sq_q);
        end
    end

    // ------------------------------------------------------------------
    // Restoring divider (one dividend bit per cycle, 48 cycles per quotient)
    //   phase 0: |sum_s| << 8 / N   -> mean (sign applied at the end: trunc0)
    //   phase 1:  sum_sq  << 8 / N  -> eq
    // ------------------------------------------------------------------
    logic        div_neg;        // mean is negative
    logic signed [15:0] r_mean;
    logic [31:0] r_eq;            // E[x^2] in Q8.8
    logic [31:0] r_var;

    wire [47:0] rem_next = {div_remainder[46:0], div_dividend[47]};
    wire signed [31:0] sum_full = r_sum + 32'(r_din_ext_q);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_count     <= '0;
            div_remainder <= '0;
            div_quotient  <= '0;
            div_dividend  <= '0;
            div_phase     <= 1'b0;
            div_neg       <= 1'b0;
            r_mean        <= '0;
            r_eq          <= '0;
        end else if (r_dv_d && r_last_d) begin
            // last element: accumulate it into the dividend (r_sum excludes it)
            // full sum including the last element (r_sum excludes it in this cycle)
            div_dividend  <= (sum_full < 0) ? 48'(-sum_full) << 8 : 48'(sum_full) << 8;
            div_neg       <= (sum_full < 0);
            div_remainder <= '0;
            div_quotient  <= '0;
            div_count     <= 7'd48;
            div_phase     <= 1'b0;
        end else if (state == S_DIVIDE && div_count > 7'd0) begin
            div_dividend  <= div_dividend << 1;
            div_remainder <= rem_next;
            if (rem_next >= 48'(r_length)) begin
                div_remainder <= rem_next - 48'(r_length);
                div_quotient  <= {div_quotient[46:0], 1'b1};
            end else begin
                div_quotient  <= {div_quotient[46:0], 1'b0};
            end
            div_count <= div_count - 7'd1;
        end else if (state == S_DIVIDE && div_count == 7'd0 && !div_phase) begin
            // quotient complete: mean = trunc0((sum_s << 8) / N) in Q8.8
            r_mean       <= div_neg ? -16'(div_quotient[15:0]) : 16'(div_quotient[15:0]);
            div_phase    <= 1'b1;
            div_count    <= 7'd48;
            div_dividend <= 48'(r_sum_sq) << 8;     // r_sum_sq already includes the last element
            div_remainder <= '0;
            div_quotient <= '0;
        end else if (state == S_DIVIDE && div_count == 7'd0 && div_phase) begin
            r_eq <= 32'(div_quotient[31:0]);
        end
    end

    // ------------------------------------------------------------------
    // var = max(0, (eq << 8) - mean * mean)   (Q16.16)
    // ------------------------------------------------------------------
    logic [63:0] mean_sq;
    logic [63:0] eq_sh;
    always_comb begin
        mean_sq = 64'(r_mean) * 64'(r_mean);
        eq_sh   = {32'd0, r_eq, 8'd0};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_var <= '0;
        else if (state == S_VARIANCE)
            r_var <= (eq_sh >= mean_sq) ? 32'(eq_sh - mean_sq) : 32'd0;
    end

    assign mean_out     = r_mean;
    assign var_out      = r_var;
    assign result_valid = (state == S_DONE);

endmodule
