// =============================================================================
// softmax_engine.sv - Full softmax over a row (3-pass architecture)
// Pass 1: Find max value (reduce_max for INT8, inline fp16_cmp_gt for FP16)
// Pass 2: Subtract max, exp via LUT, accumulate sum
// Pass 3: Normalize by reciprocal of sum, requantize to int8 / fp16
//
// Supports both INT8 (r_dtype==0) and FP16 (r_dtype==1) data paths.
// SRAM is 8-bit wide, so FP16 values require 2 reads/writes per element
// (low byte first, then high byte).
// =============================================================================
import npu_pkg::*;
import fixed_pkg::*;
import fp16_utils_pkg::*;

module softmax_engine (
    input  logic               clk,
    input  logic               rst_n,

    // Command interface
    input  logic               cmd_valid,
    output logic               cmd_ready,
    input  logic [15:0]        length,          // number of elements in row
    input  logic [15:0]        src_base,        // SRAM base address for input scores
    input  logic [15:0]        dst_base,        // SRAM base address for output probs
    input  logic [15:0]        scale_factor,    // attention scale (Q8.8)
    input  logic               causal_mask_en,  // enable causal masking
    input  logic [15:0]        causal_limit,    // mask positions > limit (+ row) to -128
    input  logic [15:0]        rows,            // number of rows (INT8 only; 0 or 1 = one row)
    input  logic [1:0]         cmd_dtype,       // 0=INT8, 1=FP16

    // SRAM read port (shared for all passes)
    output logic               sram_rd_en,
    output logic [15:0]        sram_rd_addr,
    input  logic [DATA_W-1:0]  sram_rd_data,

    // SRAM write port (shared for exp scratch and final output)
    output logic               sram_wr_en,
    output logic [15:0]        sram_wr_addr,
    output logic [DATA_W-1:0]  sram_wr_data,

    // Scratch SRAM write port (for intermediate exp values, 16-bit packed)
    output logic               scratch_wr_en,
    output logic [15:0]        scratch_wr_addr,
    output logic [15:0]        scratch_wr_data,

    // Scratch SRAM read port
    output logic               scratch_rd_en,
    output logic [15:0]        scratch_rd_addr,
    input  logic [15:0]        scratch_rd_data,

    // Status
    output logic               busy,
    output logic               done
);

    // ----------------------------------------------------------------
    // FSM States
    // ----------------------------------------------------------------
    typedef enum logic [5:0] {
        S_IDLE,
        // Pass 1: find max
        S_P1_READ,          // issue the SRAM read (registered outputs)
        S_P1_READ_W,        // request on the SRAM, data valid next cycle
        S_P1_READ_HI,       // FP16: issue the high-byte read (low byte valid here)
        S_P1_READ_HI_W,     // FP16: high-byte request on the SRAM
        S_P1_FEED,          // SRAM data valid, feed to reduce_max (INT8) / latch the FP16 element
        S_P1_FEED2,         // FP16: compare the latched element with the running max
        S_P1_WAIT,          // Wait for max_valid (INT8 only)
        // Pass 2: exp + sum
        S_P2_READ,          // issue the SRAM read (registered outputs)
        S_P2_READ_W,        // request on the SRAM, data valid next cycle
        S_P2_READ_HI,       // FP16: issue the high-byte read (low byte valid here)
        S_P2_READ_HI_W,     // FP16: high-byte request on the SRAM
        S_P2_EXP,           // SRAM data valid (INT8: latch x - max and the mask flag, FP16: latch the input)
        S_P2_EXP_SC,        // INT8: scale the registered difference (one multiply), latch the exp index
        S_P2_EXP_I8,        // INT8: drive the exp LUT address from the registered index
        S_P2_EXP_S1,        // FP16: stage 1 of x - max (alignment)
        S_P2_EXP_IDX,       // FP16: stage 2a of x - max
        S_P2_EXP_IDX2,      // FP16: stage 2b of x - max, register the difference
        S_P2_EXP_SC1,       // FP16 (scale != 1.0): multiply stage 1 of diff * scale
        S_P2_EXP_SC2,       // FP16 (scale != 1.0): multiply stage 2, register the scaled difference
        S_P2_EXP_LUT,       // FP16: drive the exp LUT address from the registered difference
        S_P2_EXP_ADD,       // FP16: exp value valid, latch it
        S_P2_EXP_ADD2,      // FP16: stage 1 of the sum from the latched exp value
        S_P2_FEED,          // Exp data valid, feed to sum, write scratch (FP16: add stage 2a)
        S_P2_FEED2,         // FP16: add stage 2b (round + saturate)
        S_P2_WAIT,          // Wait for sum_valid (INT8 only)
        // Pass 3: normalize
        S_P3_RECIP,         // Drive recip LUT address
        S_P3_RECIP_WAIT,    // Recip data valid, latch
        S_P3_READ,          // Drive scratch read address (or SRAM low byte for FP16 output read-back)
        S_P3_READ_HI,       // FP16: read high byte of scratch (unused - scratch is 16-bit)
        S_P3_NORM,          // Scratch data valid: latch it
        S_P3_NORM_IN,       // INT8: multiply the latched value; FP16: multiply stage 1
        S_P3_NORM_S1,       // FP16: multiply stage 2
        S_P3_NORM_S2,       // FP16: issue the low-byte write (registered outputs)
        S_P3_NORM_S3,       // FP16: low-byte write on the SRAM, issue the high-byte write
        S_P3_INT8_WR,       // INT8: issue the byte write (registered outputs)
        S_P3_INT8_WR2,      // INT8: byte write on the SRAM
        S_P3_WRITE_HI,      // FP16: high-byte write on the SRAM
        S_ROW_INIT,         // INT8 multi-row: start the next row
        S_DONE
    } state_t;

    state_t state, state_nxt;

    // ------------------------------------------------------------------
    // Two-stage FP16 adder for the softmax sum and max subtraction.
    // fp16_utils::fp16_add is one combinational block of ~30 logic levels
    // (3.7 ns), too long for one 300 MHz cycle.  The algorithm below is the
    // same, split after the alignment step: stage 1 (decode, special cases,
    // operand swap, alignment with sticky bit) ends in a register, stage 2
    // (add/subtract, normalise, round, saturate) starts from it.  The result
    // is bit-identical to fp16_add (checked by simulation).
    // ------------------------------------------------------------------
    typedef struct packed {
        logic        special;     // result is already final
        logic [15:0] result;      // final result when special
        logic        do_sub;
        logic        lg_sign;
        logic [4:0]  lg_exp;
        logic [13:0] lg_mant;
        logic [13:0] sm_mant;     // aligned, sticky folded into bit 0
    } fp16_add_s1_t;

    function automatic fp16_add_s1_t fp16_add_stage1(input logic [15:0] a, input logic [15:0] b);
        logic a_sign, b_sign;
        logic [4:0] a_exp, b_exp;
        logic [9:0] a_mant, b_mant;
        logic a_is_nan, b_is_nan, a_is_inf, b_is_inf, a_is_zero, b_is_zero;
        logic swap;
        logic [13:0] sm_mant;
        logic sticky;
        integer i;
        a_sign = a[15]; a_exp = a[14:10]; a_mant = a[9:0];
        b_sign = b[15]; b_exp = b[14:10]; b_mant = b[9:0];
        a_is_nan  = (a_exp == 5'h1F) && (a_mant != 10'h0);
        b_is_nan  = (b_exp == 5'h1F) && (b_mant != 10'h0);
        a_is_inf  = (a_exp == 5'h1F) && (a_mant == 10'h0);
        b_is_inf  = (b_exp == 5'h1F) && (b_mant == 10'h0);
        a_is_zero = (a_exp == 5'h00) && (a_mant == 10'h0);
        b_is_zero = (b_exp == 5'h00) && (b_mant == 10'h0);
        fp16_add_stage1 = '0;
        fp16_add_stage1.special = 1'b1;
        if (a_is_nan || b_is_nan) begin fp16_add_stage1.result = 16'h7FFF; return fp16_add_stage1; end
        if (a_is_inf && b_is_inf) begin
            fp16_add_stage1.result = (a_sign != b_sign) ? 16'h7FFF : {a_sign, 5'h1F, 10'h0};
            return fp16_add_stage1;
        end
        if (a_is_inf) begin fp16_add_stage1.result = a; return fp16_add_stage1; end
        if (b_is_inf) begin fp16_add_stage1.result = b; return fp16_add_stage1; end
        if (a_is_zero && b_is_zero) begin fp16_add_stage1.result = {a_sign & b_sign, 15'h0}; return fp16_add_stage1; end
        if (a_is_zero) begin fp16_add_stage1.result = b; return fp16_add_stage1; end
        if (b_is_zero) begin fp16_add_stage1.result = a; return fp16_add_stage1; end
        if (a_exp == 5'h00) begin fp16_add_stage1.result = b; return fp16_add_stage1; end
        if (b_exp == 5'h00) begin fp16_add_stage1.result = a; return fp16_add_stage1; end
        swap = (a_exp > b_exp || (a_exp == b_exp && a_mant >= b_mant)) ? 1'b0 : 1'b1;
        if (swap) begin
            fp16_add_stage1.lg_sign = b_sign; fp16_add_stage1.lg_exp = b_exp; fp16_add_stage1.lg_mant = {1'b1, b_mant, 3'b000};
            fp16_add_stage1.do_sub  = (b_sign != a_sign);
            sm_mant = {1'b1, a_mant, 3'b000};
        end else begin
            fp16_add_stage1.lg_sign = a_sign; fp16_add_stage1.lg_exp = a_exp; fp16_add_stage1.lg_mant = {1'b1, a_mant, 3'b000};
            fp16_add_stage1.do_sub  = (a_sign != b_sign);
            sm_mant = {1'b1, b_mant, 3'b000};
        end
        sticky = 1'b0;
        for (i = 0; i < (fp16_add_stage1.lg_exp - (swap ? a_exp : b_exp)); i = i + 1) begin
            sticky  = sticky | sm_mant[0];
            sm_mant = {1'b0, sm_mant[13:1]};
        end
        sm_mant[0] = sm_mant[0] | sticky;
        fp16_add_stage1.sm_mant  = sm_mant;
        fp16_add_stage1.special  = 1'b0;
        return fp16_add_stage1;
    endfunction

    typedef struct packed {
        logic        special;
        logic [15:0] result;
        logic        res_sign;
        logic signed [6:0] res_exp;
        logic [13:0] norm_mant;
    } fp16_add_s2a_t;

    // stage 2a: add/subtract the aligned mantissas and normalise
    function automatic fp16_add_s2a_t fp16_add_stage2a(input fp16_add_s1_t s1);
        logic [14:0] sum_mant;
        logic signed [6:0] res_exp;
        logic [13:0] norm_mant;
        logic [9:0] final_mant;
        logic [3:0] lzc;
        logic sticky;
        fp16_add_stage2a = '0;
        fp16_add_stage2a.special = 1'b1;
        fp16_add_stage2a.result  = s1.result;
        if (s1.special) return fp16_add_stage2a;
        if (s1.do_sub) sum_mant = {1'b0, s1.lg_mant} - {1'b0, s1.sm_mant};
        else           sum_mant = {1'b0, s1.lg_mant} + {1'b0, s1.sm_mant};
        res_exp = {2'b00, s1.lg_exp};
        if (sum_mant == 15'h0) begin fp16_add_stage2a.result = 16'h0000; return fp16_add_stage2a; end
        if (sum_mant[14]) begin
            sticky = sum_mant[0];
            sum_mant = {1'b0, sum_mant[14:1]};
            sum_mant[0] = sum_mant[0] | sticky;
            res_exp = res_exp + 7'sd1;
        end else begin
            // leading-zero count of sum_mant[13:0] as an explicit priority
            // encoder (bit 14 is 0 here and sum_mant != 0): the same result in
            // every simulator and in synthesis
            casez (sum_mant[13:0])
                14'b1?????????????: lzc = 4'd0;
                14'b01????????????: lzc = 4'd1;
                14'b001???????????: lzc = 4'd2;
                14'b0001??????????: lzc = 4'd3;
                14'b00001?????????: lzc = 4'd4;
                14'b000001????????: lzc = 4'd5;
                14'b0000001???????: lzc = 4'd6;
                14'b00000001??????: lzc = 4'd7;
                14'b000000001?????: lzc = 4'd8;
                14'b0000000001????: lzc = 4'd9;
                14'b00000000001???: lzc = 4'd10;
                14'b000000000001??: lzc = 4'd11;
                14'b0000000000001?: lzc = 4'd12;
                14'b00000000000001: lzc = 4'd13;
                default:           lzc = 4'd14;   // not reached (sum_mant != 0)
            endcase
            if (lzc > 0) begin
                if (res_exp - {3'b000, lzc} < 7'sd1) begin
                    if (res_exp > 7'sd1) begin
                        sum_mant = sum_mant << (res_exp - 7'sd1);
                        res_exp  = 7'sd1;
                    end
                end else begin
                    sum_mant = sum_mant << lzc;
                    res_exp  = res_exp - {3'b000, lzc};
                end
            end
        end
        norm_mant = sum_mant[13:0];
        fp16_add_stage2a.special   = 1'b0;
        fp16_add_stage2a.res_sign  = s1.lg_sign;
        fp16_add_stage2a.res_exp   = res_exp;
        fp16_add_stage2a.norm_mant = norm_mant;
        return fp16_add_stage2a;
    endfunction

    // stage 2b: round to nearest-even and saturate
    function automatic logic [15:0] fp16_add_stage2b(input fp16_add_s2a_t s2a);
        logic signed [6:0] res_exp;
        logic [13:0] norm_mant;
        logic [9:0] final_mant;
        logic [4:0] final_exp;
        if (s2a.special) return s2a.result;
        res_exp   = s2a.res_exp;
        norm_mant = s2a.norm_mant;
        begin
            logic guard, round_bit, sticky_bit, round_up;
            guard      = norm_mant[2];
            round_bit  = norm_mant[1];
            sticky_bit = norm_mant[0];
            round_up   = guard & (round_bit | sticky_bit | norm_mant[3]);
            final_mant = norm_mant[12:3];
            if (round_up) begin
                if (final_mant == 10'h3FF) begin
                    final_mant = 10'h000;
                    res_exp = res_exp + 7'sd1;
                end else begin
                    final_mant = final_mant + 10'h001;
                end
            end
        end
        if (res_exp >= 7'sd31) return {s2a.res_sign, 5'h1F, 10'h0};
        if (res_exp <= 7'sd0)  return {s2a.res_sign, 15'h0};
        return {s2a.res_sign, res_exp[4:0], final_mant};
    endfunction

    // Two-stage FP16 multiplier for the softmax normalisation (same split
    // idea as the adder: stage 1 decodes and forms the 11x11 mantissa product
    // and the exponent sum; stage 2 normalises and rounds).  Bit-identical
    // to fp16_utils::fp16_mul (checked by simulation).
    typedef struct packed {
        logic        special;
        logic [15:0] result;
        logic        res_sign;
        logic signed [6:0] res_exp;
        logic [21:0] product;
    } fp16_mul_s1_t;

    function automatic fp16_mul_s1_t fp16_mul_stage1(input logic [15:0] a, input logic [15:0] b);
        logic [4:0]  a_exp, b_exp;
        logic [9:0]  a_mant, b_mant;
        logic a_is_nan, b_is_nan, a_is_inf, b_is_inf, a_is_zero, b_is_zero;
        fp16_mul_stage1 = '0;
        fp16_mul_stage1.special = 1'b1;
        a_exp = a[14:10]; a_mant = a[9:0];
        b_exp = b[14:10]; b_mant = b[9:0];
        fp16_mul_stage1.res_sign = a[15] ^ b[15];
        a_is_nan  = (a_exp == 5'h1F) && (a_mant != 10'h0);
        b_is_nan  = (b_exp == 5'h1F) && (b_mant != 10'h0);
        a_is_inf  = (a_exp == 5'h1F) && (a_mant == 10'h0);
        b_is_inf  = (b_exp == 5'h1F) && (b_mant == 10'h0);
        a_is_zero = (a_exp == 5'h00);
        b_is_zero = (b_exp == 5'h00);
        if (a_is_nan || b_is_nan)                                       begin fp16_mul_stage1.result = 16'h7FFF; return fp16_mul_stage1; end
        if ((a_is_inf && b_is_zero) || (b_is_inf && a_is_zero))         begin fp16_mul_stage1.result = 16'h7FFF; return fp16_mul_stage1; end
        if (a_is_inf || b_is_inf)                                       begin fp16_mul_stage1.result = {fp16_mul_stage1.res_sign, 5'h1F, 10'h0}; return fp16_mul_stage1; end
        if (a_is_zero || b_is_zero)                                     begin fp16_mul_stage1.result = {fp16_mul_stage1.res_sign, 15'h0}; return fp16_mul_stage1; end
        fp16_mul_stage1.product = {1'b1, a_mant} * {1'b1, b_mant};
        fp16_mul_stage1.res_exp = {2'b00, a_exp} + {2'b00, b_exp} - 7'sd15;
        fp16_mul_stage1.special = 1'b0;
        return fp16_mul_stage1;
    endfunction

    function automatic logic [15:0] fp16_mul_stage2(input fp16_mul_s1_t s1);
        logic signed [6:0] res_exp;
        logic [9:0]  final_mant;
        logic [21:0] product;
        if (s1.special) return s1.result;
        product = s1.product;
        res_exp = s1.res_exp;
        if (product[21]) begin
            logic guard, round_bit, sticky_bit, round_up;
            guard      = product[10];
            round_bit  = product[9];
            sticky_bit = |product[8:0];
            round_up   = guard & (round_bit | sticky_bit | product[11]);
            final_mant = product[20:11];
            if (round_up) begin
                if (final_mant == 10'h3FF) begin final_mant = 10'h000; res_exp = res_exp + 7'sd1; end
                else final_mant = final_mant + 10'h001;
            end
            res_exp = res_exp + 7'sd1;
        end else begin
            logic guard, round_bit, sticky_bit, round_up;
            guard      = product[9];
            round_bit  = product[8];
            sticky_bit = |product[7:0];
            round_up   = guard & (round_bit | sticky_bit | product[10]);
            final_mant = product[19:10];
            if (round_up) begin
                if (final_mant == 10'h3FF) begin final_mant = 10'h000; res_exp = res_exp + 7'sd1; end
                else final_mant = final_mant + 10'h001;
            end
        end
        if (res_exp >= 7'sd31) return {s1.res_sign, 5'h1F, 10'h0};
        if (res_exp <= 7'sd0)  return {s1.res_sign, 15'h0};
        return {s1.res_sign, res_exp[4:0], final_mant};
    endfunction

    // ----------------------------------------------------------------
    // Registered command parameters
    // ----------------------------------------------------------------
    logic [15:0] r_length, r_src_base, r_dst_base, r_scale_factor, r_causal_limit;
    logic        r_causal_mask_en;
    // Multi-row (INT8): row counter and per-row base offsets (running adds)
    logic [15:0] r_rows, r_row, r_row_src_off_q, r_row_dst_off_q;
    logic [15:0] r_row_limit;        // causal limit of the current row (base + row)
    // ----------------------------------------------------------------
    // Attention scale for the FP16 path: the Q8.8 scale factor is converted
    // to FP16 when the command is latched (truncating, no rounding):
    //   x = scale (256 = 1.0), k = floor(log2 x), exp_field = k + 7,
    //   mantissa = (k <= 10) ? (x << (10-k)) : (x >> (k-10)), low 10 bits
    // e.g. 256 -> 0x3C00, 128 -> 0x3800, 64 -> 0x3400, 512 -> 0x4000,
    //      192 -> 0x3A00.
    // ----------------------------------------------------------------
    logic [15:0] r_scale_fp16;       // scale as FP16 (command latched)
    logic        r_scale_identity;   // scale == 1.0: exp LUT index is the plain difference
    function automatic logic [15:0] q88_to_fp16(input logic [15:0] x_in);
        automatic logic [15:0] x = (x_in == 16'd0) ? 16'd256 : x_in;
        automatic logic [3:0]  k = 0;                 // floor(log2 x)
        automatic logic [15:0] v = x;
        automatic logic [9:0]  mant;
        for (int i = 15; i >= 0; i--) begin
            if (k == 0 && v[i]) k = 4'(i);
        end
        if (k <= 4'd10)
            mant = 10'((x << (4'd10 - k)) & 16'h03FF);
        else
            mant = 10'((x >> (k - 4'd10)) & 16'h03FF);
        q88_to_fp16 = {1'b0, (5'(k) + 5'd7), mant};
    endfunction
    // FP16 scale multiply pipeline (only when scale != 1.0): diff * r_scale_fp16
    fp16_mul_s1_t r_sc_s1;
    logic [15:0]  r_fp16_scaled_q;
    // INT8 pass 2: masked flag and the (x - max) difference registered before the scale multiply
    logic        r_masked_q;
    logic signed [7:0] r_d_q;
    logic [15:0] r_idx;
    logic [1:0]  r_dtype;           // Latched dtype: 0=INT8, 1=FP16

    // ----------------------------------------------------------------
    // FP16 internal registers
    // ----------------------------------------------------------------
    logic [15:0] r_max_val_fp16;    // FP16 max value for pass 1
    logic [15:0] r_sum_val_fp16;    // FP16 sum for pass 2
    logic [15:0] r_recip_val_fp16;  // FP16 reciprocal for pass 3
    logic [7:0]  lo_byte;           // Low byte staging for 2-byte SRAM reads
    logic [15:0] fp16_rd_val;       // Assembled FP16 value from 2 reads

    // ----------------------------------------------------------------
    // Sub-module wires (INT8 path)
    // ----------------------------------------------------------------
    // reduce_max
    logic              rmax_start;
    logic              rmax_din_valid;
    logic signed [7:0] rmax_din;
    logic              rmax_din_last;
    logic signed [7:0] rmax_result;
    logic              rmax_valid;
    logic signed [7:0] r_max_val;  // latched max (INT8)

    // exp_lut (INT8)
    logic [7:0]        exp_addr;
    logic [15:0]       exp_data;

    // graph_exp_lut_fp16
    logic [7:0]        exp_fp16_addr;
    logic [15:0]       exp_fp16_data;

    // reduce_sum
    logic              rsum_start;
    logic              rsum_din_valid;
    logic signed [15:0] rsum_din;
    logic              rsum_din_last;
    logic signed [31:0] rsum_result;
    logic              rsum_valid;
    logic [15:0]       r_sum_val;  // latched sum (unsigned portion, INT8)

    // recip_lut
    logic [9:0]        recip_addr_fp16; // FP16 path: mantissa field of the FP16 sum
    logic [15:0]       recip_fp16_data; // recip_fp16_lut output: 1 / (1 + M/1024)
    logic [11:0]       recip_addr12;   // INT8 path: (Q8.8 sum + 8) >> 4
    logic [15:0]       recip12_data;   // INT8 reciprocal ROM output
    logic [15:0]       recip_data;
    logic [15:0]       r_recip_val; // latched reciprocal (INT8)

    // Pipeline registers
    logic signed [7:0] p_rd_data;   // latched SRAM read data
    logic [15:0]       p_exp_val;   // latched exp LUT output
    logic [15:0]       p_scratch;   // latched scratch read data

    // FP16 intermediate computation wires
    logic [15:0]       fp16_diff;        // fp16_sub result (x - max)
    logic [15:0]       fp16_norm_result; // normalized FP16 output

    // ----------------------------------------------------------------
    // Convenience: is this FP16 mode?
    // ----------------------------------------------------------------
    wire is_fp16 = (r_dtype == 2'd1);

    // ----------------------------------------------------------------
    // Sub-module instantiations
    // ----------------------------------------------------------------
    reduce_max u_reduce_max (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (rmax_start),
        .din_valid (rmax_din_valid),
        .din       (rmax_din),
        .din_last  (rmax_din_last),
        .max_val   (rmax_result),
        .max_valid (rmax_valid)
    );

    exp_lut u_exp_lut (
        .clk      (clk),
        .addr     (exp_addr),
        .data_out (exp_data)
    );

    graph_exp_lut_fp16 u_exp_lut_fp16 (
        .clk      (clk),
        .addr     (exp_fp16_addr),
        .data_out (exp_fp16_data)
    );

    reduce_sum u_reduce_sum (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (rsum_start),
        .din_valid (rsum_din_valid),
        .din       (rsum_din),
        .din_last  (rsum_din_last),
        .sum_val   (rsum_result),
        .sum_valid (rsum_valid)
    );

    // FP16 normalisation: reciprocal of the sum's mantissa (1024 x 16 ROM);
    // the exponent is rescaled in S_P3_RECIP_WAIT so that the result is 1 / S
    recip_fp16_lut u_recip_fp16_lut (
        .clk      (clk),
        .addr     (recip_addr_fp16),
        .data_out (recip_fp16_data)
    );
    // INT8 normalisation: 12-bit index into a 4096 x 16 reciprocal ROM
    recip_lut12 u_recip_lut12 (
        .clk      (clk),
        .addr     (recip_addr12),
        .data_out (recip12_data)
    );

    // ----------------------------------------------------------------
    // FSM transition
    // ----------------------------------------------------------------
    logic [15:0] fp16_assembled;   // FP16 element assembled from two SRAM bytes
    fp16_add_s1_t r_s1_sub, r_s1_sum;   // stage-1 results of the two FP16 adds
    fp16_add_s2a_t r_s2a_sum;           // stage-2a result of the sum
    fp16_add_s2a_t r_s2a_sub;           // stage-2a result of x - max
    logic [15:0] r_fp16_diff_q;         // x - max (registered)
    logic [15:0] r_fp16_in_q;           // masked input element (registered)
    logic [15:0] r_fp16_p1_q;           // pass-1 element (registered before the max compare)
    logic [15:0] r_exp_fp16_q;          // exp LUT output, latched for the scratch write
    logic [15:0] r_fp16_norm_out;        // normalised FP16 output (registered, pipelined multiply)
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) state <= S_IDLE;
        else        state <= state_nxt;

    always_comb begin
        state_nxt = state;
        case (state)
            S_IDLE: if (cmd_valid) state_nxt = S_P1_READ;

            // ----- Pass 1: Find max -----
            S_P1_READ: begin
                if (is_fp16)
                    state_nxt = S_P1_READ_W;    // need second byte
                else
                    state_nxt = S_P1_READ_W;
            end

            S_P1_READ_W: begin
                // request on the SRAM this cycle, data valid next cycle
                if (is_fp16)
                    state_nxt = S_P1_READ_HI;   // low byte valid there, issue the high byte
                else
                    state_nxt = S_P1_FEED;      // INT8: data valid there
            end

            S_P1_READ_HI:  state_nxt = S_P1_READ_HI_W;
            S_P1_READ_HI_W: state_nxt = S_P1_FEED;   // high byte valid there

            S_P1_FEED: begin
                if (is_fp16)
                    state_nxt = S_P1_FEED2;     // FP16: compare the registered element next
                else if (r_idx == r_length - 16'd1)
                    state_nxt = S_P1_WAIT;
                else
                    state_nxt = S_P1_READ;
            end

            S_P1_FEED2: begin
                if (r_idx == r_length - 16'd1)
                    state_nxt = S_P2_READ;      // FP16: max tracked inline, skip S_P1_WAIT
                else
                    state_nxt = S_P1_READ;
            end

            S_P1_WAIT: if (rmax_valid) state_nxt = S_P2_READ;

            // ----- Pass 2: exp + sum -----
            S_P2_READ: state_nxt = S_P2_READ_W;

            S_P2_READ_W: begin
                // request on the SRAM this cycle, data valid next cycle
                if (is_fp16)
                    state_nxt = S_P2_READ_HI;
                else
                    state_nxt = S_P2_EXP;
            end

            S_P2_READ_HI:  state_nxt = S_P2_READ_HI_W;
            S_P2_READ_HI_W: state_nxt = S_P2_EXP;   // high byte valid there

            S_P2_EXP:  state_nxt = is_fp16 ? S_P2_EXP_S1 : S_P2_EXP_SC;
            S_P2_EXP_SC: state_nxt = S_P2_EXP_I8;
            S_P2_EXP_I8: state_nxt = S_P2_FEED;
            S_P2_EXP_S1: state_nxt = S_P2_EXP_IDX;
            S_P2_EXP_IDX: state_nxt = S_P2_EXP_IDX2;
            S_P2_EXP_IDX2: state_nxt = r_scale_identity ? S_P2_EXP_LUT : S_P2_EXP_SC1;
            S_P2_EXP_SC1: state_nxt = S_P2_EXP_SC2;
            S_P2_EXP_SC2: state_nxt = S_P2_EXP_LUT;
            S_P2_EXP_LUT: state_nxt = S_P2_EXP_ADD;
            S_P2_EXP_ADD: state_nxt = S_P2_EXP_ADD2;
            S_P2_EXP_ADD2: state_nxt = S_P2_FEED;

            S_P2_FEED: begin
                if (is_fp16)
                    state_nxt = S_P2_FEED2;     // FP16: finish the add next cycle
                else if (r_idx == r_length - 16'd1)
                    state_nxt = S_P2_WAIT;
                else
                    state_nxt = S_P2_READ;
            end

            S_P2_FEED2: begin
                if (r_idx == r_length - 16'd1)
                    state_nxt = S_P3_RECIP;     // FP16: sum tracked inline, skip S_P2_WAIT
                else
                    state_nxt = S_P2_READ;
            end

            S_P2_WAIT: if (rsum_valid) state_nxt = S_P3_RECIP;

            // ----- Pass 3: normalize -----
            S_P3_RECIP:      state_nxt = S_P3_RECIP_WAIT;
            S_P3_RECIP_WAIT: state_nxt = S_P3_READ;

            S_P3_READ: begin
                // Scratch SRAM is 16-bit wide, so no S_P3_READ_HI needed
                state_nxt = S_P3_NORM;
            end

            S_P3_READ_HI: state_nxt = S_P3_NORM; // reserved, not used currently

            S_P3_NORM: state_nxt = S_P3_NORM_IN;     // scratch data latched first

            S_P3_NORM_IN: begin
                if (is_fp16)
                    state_nxt = S_P3_NORM_S1;    // multiply stage 2 next
                else
                    state_nxt = S_P3_INT8_WR;    // product registered, written next
            end

            S_P3_INT8_WR:  state_nxt = S_P3_INT8_WR2;
            S_P3_INT8_WR2: begin
                if (r_idx == r_length - 16'd1) begin
                    if (r_row + 16'd1 < r_rows)
                        state_nxt = S_ROW_INIT;   // more rows to go
                    else
                        state_nxt = S_DONE;
                end else begin
                    state_nxt = S_P3_READ;
                end
            end

            S_ROW_INIT: state_nxt = S_P1_READ;

            S_P3_NORM_S1: state_nxt = S_P3_NORM_S2;
            S_P3_NORM_S2: state_nxt = S_P3_NORM_S3;
            S_P3_NORM_S3: state_nxt = S_P3_WRITE_HI;
            S_P3_WRITE_HI: begin
                if (r_idx == r_length - 16'd1) begin
                    if (r_row + 16'd1 < r_rows)
                        state_nxt = S_ROW_INIT;   // more rows to go
                    else
                        state_nxt = S_DONE;
                end else begin
                    state_nxt = S_P3_READ;
                end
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
            r_length        <= '0;
            r_src_base      <= '0;
            r_dst_base      <= '0;
            r_scale_factor  <= '0;
            r_causal_mask_en<= 1'b0;
            r_causal_limit  <= '0;
            r_dtype         <= '0;
            r_rows          <= 16'd1;
            r_row           <= 16'd0;
            r_scale_fp16    <= 16'h3C00;
            r_scale_identity <= 1'b1;
            r_row_src_off_q <= 16'd0;
            r_row_dst_off_q <= 16'd0;
        end else if (state == S_IDLE && cmd_valid) begin
            // length is in elements, except for a single-row FP16 command whose
            // descriptor size is in bytes (2 bytes per element)
            r_length        <= (cmd_dtype == 2'd1 && rows <= 16'd1) ? {1'b0, length[15:1]} : length;
            r_src_base      <= src_base;
            r_dst_base      <= dst_base;
            r_scale_factor  <= (scale_factor == 16'd0) ? 16'd256 : scale_factor;   // 0 means 1.0
            r_scale_fp16    <= q88_to_fp16(scale_factor);
            r_scale_identity <= ((scale_factor == 16'd0) || (scale_factor == 16'd256));
            r_causal_mask_en<= causal_mask_en;
            r_causal_limit  <= causal_limit;
            r_dtype         <= cmd_dtype;
            // rows: 0 or 1 means one row (both dtypes)
            r_rows          <= (rows > 16'd1) ? rows : 16'd1;
            r_row           <= 16'd0;
            r_row_src_off_q <= 16'd0;
            r_row_dst_off_q <= 16'd0;
        end else if (state == S_ROW_INIT) begin
            // next row: bases advance by one row length, index restarts
            r_row           <= r_row + 16'd1;
            // FP16 elements are 2 bytes: one row is 2 * length bytes
            r_row_src_off_q <= r_row_src_off_q + (is_fp16 ? {r_length[14:0], 1'b0} : r_length);
            r_row_dst_off_q <= r_row_dst_off_q + (is_fp16 ? {r_length[14:0], 1'b0} : r_length);
        end
    end
    assign r_row_limit = r_causal_limit + r_row;

    // ----------------------------------------------------------------
    // Index counter (reused across passes)
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_idx <= '0;
        else if (state == S_IDLE && cmd_valid)
            r_idx <= '0;
        else if (state == S_ROW_INIT)
            r_idx <= '0;   // INT8: next row restarts at element 0
        // Pass 1 -> next element
        else if (state == S_P1_FEED && state_nxt == S_P1_READ)
            r_idx <= r_idx + 16'd1;
        // Pass 1 done -> reset for pass 2
        else if (!is_fp16 && state == S_P1_WAIT && rmax_valid)
            r_idx <= '0;
        else if (is_fp16 && state == S_P1_FEED2 && r_idx == r_length - 16'd1)
            r_idx <= '0;  // FP16: reset for pass 2 at end of pass 1
        else if (is_fp16 && state == S_P1_FEED2 && state_nxt == S_P1_READ)
            r_idx <= r_idx + 16'd1;
        // Pass 2 -> next element
        else if (state == S_P2_FEED && state_nxt == S_P2_READ)
            r_idx <= r_idx + 16'd1;
        // Pass 2 done -> reset for pass 3
        else if (!is_fp16 && state == S_P2_WAIT && rsum_valid)
            r_idx <= '0;
        else if (is_fp16 && state == S_P2_FEED2 && r_idx == r_length - 16'd1)
            r_idx <= '0;  // FP16: reset for pass 3 at end of pass 2
        else if (is_fp16 && state == S_P2_FEED2 && state_nxt == S_P2_READ)
            r_idx <= r_idx + 16'd1;
        // Pass 3 -> next element (INT8: after S_P3_NORM, FP16: after S_P3_WRITE_HI)
        else if (!is_fp16 && state == S_P3_INT8_WR2 && state_nxt == S_P3_READ)
            r_idx <= r_idx + 16'd1;
        else if (is_fp16 && state == S_P3_WRITE_HI && state_nxt == S_P3_READ)
            r_idx <= r_idx + 16'd1;
    end

    // ----------------------------------------------------------------
    // Latch max value after pass 1 (INT8)
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_max_val <= -8'sd128;
        else if (rmax_valid)
            r_max_val <= rmax_result;
    end

    // ----------------------------------------------------------------
    // FP16 max tracking (pass 1) - inline using fp16_cmp_gt
    // Initialize to 0xFC00 (negative infinity in FP16)
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_max_val_fp16 <= 16'hFC00;
        else if ((state == S_IDLE && cmd_valid) || state == S_ROW_INIT)
            r_max_val_fp16 <= 16'hFC00;  // reset to -inf at the start of every row
        else if (is_fp16 && state == S_P1_FEED)
            r_fp16_p1_q <= fp16_assembled;      // SRAM bytes registered first
        else if (is_fp16 && state == S_P1_FEED2) begin
            // Compare the registered element with the running max
            if (r_causal_mask_en && r_idx > r_row_limit) begin
                // Masked position: treat as -inf, don't update max
            end else if (fp16_cmp_gt(r_fp16_p1_q, r_max_val_fp16)) begin
                r_max_val_fp16 <= r_fp16_p1_q;
            end
        end
    end

    // ----------------------------------------------------------------
    // FP16 sum accumulation (pass 2) - inline using fp16_add
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_sum_val_fp16 <= 16'h0000;
        else if (state == S_P1_FEED2 && is_fp16 && r_idx == r_length - 16'd1)
            r_sum_val_fp16 <= 16'h0000;  // reset sum at end of pass 1
        else if (!is_fp16 && state == S_P1_WAIT && rmax_valid)
            r_sum_val_fp16 <= 16'h0000;  // also reset on INT8 path transition (benign)
        else if (is_fp16 && state == S_P2_FEED)
            r_s2a_sum <= fp16_add_stage2a(r_s1_sum);      // stage 2a of the pipelined add
        else if (is_fp16 && state == S_P2_FEED2)
            r_sum_val_fp16 <= fp16_add_stage2b(r_s2a_sum); // stage 2b: round + saturate
    end


    // ----------------------------------------------------------------
    // FP16 reciprocal latch (pass 3)
    // Convert recip_lut output (Q0.16 unsigned) to FP16.
    // recip_lut[i] = round(65536 / i), so the value represents 1/sum_approx.
    // We convert this Q0.16 value to FP16 for use with fp16_mul.
    // ----------------------------------------------------------------
    // Q0.16 to FP16 conversion helper: value / 65536.0
    // The recip_lut output is an unsigned 16-bit integer representing a Q0.16
    // fractional value. To convert to FP16: treat it as an integer, convert
    // to FP16, then multiply by FP16(1/256) twice (or FP16(1/65536)).
    // Simpler: use the int-to-fp16 approach for the upper byte, then adjust exponent.
    //
    // Actually, simplest practical approach: we use the recip_lut output as-is
    // for INT8, and for FP16 we convert the 16-bit Q0.16 recip value to FP16
    // by finding the MSB and building the float.

    // 1 / S with S = (1 + M/1024) * 2^(Es - 15) (positive normal FP16):
    //   T = recip_fp16_lut[M] = (1 + t/1024) * 2^(Et - 15)
    //   1 / S = T * 2^(15 - Es) = (1 + t/1024) * 2^(Et + 15 - Es - 15)
    //   -> {0, ne = Et + 15 - Es, t}
    // Boundary cases produce 0 (zero / denormal / infinite sum, or an
    // exponent that cannot be represented); ne >= 31 saturates to +inf.
    logic [4:0]  recip_es, recip_et;
    logic signed [5:0] recip_ne;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_recip_val_fp16 <= 16'h0000;
        else if (state == S_P3_RECIP_WAIT && is_fp16) begin
            recip_es = r_sum_val_fp16[14:10];
            recip_et = recip_fp16_data[14:10];
            recip_ne = $signed({1'b0, recip_et}) + 6'sd15 - $signed({1'b0, recip_es});
            if (recip_es == 5'd0 || recip_es == 5'd31 || recip_ne <= 6'sd0)
                r_recip_val_fp16 <= 16'h0000;
            else if (recip_ne >= 6'sd31)
                r_recip_val_fp16 <= 16'h7C00;
            else
                r_recip_val_fp16 <= {1'b0, recip_ne[4:0], recip_fp16_data[9:0]};
        end
    end

    // ----------------------------------------------------------------
    // Latch sum value after pass 2 (take lower 16 bits as Q8.8) - INT8
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r_sum_val <= '0;
        else if (rsum_valid)
            r_sum_val <= rsum_result[15:0];
    end

    // ----------------------------------------------------------------
    // Latch reciprocal value after pass 3 recip LUT read - INT8
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (state == S_P3_RECIP_WAIT && !is_fp16)
            r_recip_val <= recip12_data;
    end

    // ----------------------------------------------------------------
    // FP16 2-byte read staging: latch low byte, assemble on high byte
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        // Latch low byte when it arrives (1 cycle after S_P1_READ / S_P2_READ)
        // Data from S_P1_READ arrives when state == S_P1_READ_HI
        // Data from S_P2_READ arrives when state == S_P2_READ_HI
        if (state == S_P1_READ_HI || state == S_P2_READ_HI)
            lo_byte <= sram_rd_data;
    end

    // Combinational assembly of the full FP16 value from {high_byte, lo_byte}.
    // High byte arrives from SRAM 1 cycle after S_P1_READ_HI / S_P2_READ_HI,
    // i.e. when state == S_P1_FEED or S_P2_EXP respectively.
    // This combinational signal is used immediately for exp LUT addressing (pass 2)
    // and max comparison (pass 1).
    always_comb begin
        fp16_assembled = {sram_rd_data, lo_byte};
    end

    // Register the assembled value for use in subsequent cycles
    always_ff @(posedge clk) begin
        if (is_fp16 && (state == S_P1_FEED || state == S_P2_EXP))
            fp16_rd_val <= fp16_assembled;
    end

    // ----------------------------------------------------------------
    // Pipeline register: latch SRAM read data (INT8 path)
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!is_fp16 && (state == S_P1_FEED || state == S_P2_EXP))
            p_rd_data <= signed'(sram_rd_data);
    end

    // Latch exp LUT output (available 1 cycle after addr driven)
    always_ff @(posedge clk) begin
        p_exp_val <= exp_data;
    end

    // Latch scratch read data
    always_ff @(posedge clk) begin
        if (state == S_P3_READ)
            p_scratch <= scratch_rd_data;
    end

    // ----------------------------------------------------------------
    // SRAM read port control
    // ----------------------------------------------------------------
    // In FP16 mode, each element occupies 2 bytes at addr = base + idx*2
    // and base + idx*2 + 1. Read low byte first, then high byte.
    // The SRAM read port outputs are registered (issued in the READ state,
    // on the SRAM in the following wait state), so no engine state logic
    // sits on the shared SRAM port pins.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_rd_en   <= 1'b0;
            sram_rd_addr <= 16'd0;
        end else begin
            sram_rd_en <= 1'b0;
            case (state)
                S_P1_READ: begin
                    sram_rd_en <= 1'b1;
                    if (is_fp16)
                        sram_rd_addr <= r_src_base + r_row_src_off_q + {r_idx[14:0], 1'b0};   // idx*2 (low byte)
                    else
                        sram_rd_addr <= r_src_base + r_row_src_off_q + r_idx;
                end
                S_P1_READ_HI: begin
                    sram_rd_en   <= 1'b1;
                    sram_rd_addr <= r_src_base + r_row_src_off_q + {r_idx[14:0], 1'b0} + 16'd1;  // idx*2+1 (high byte)
                end
                S_P2_READ: begin
                    sram_rd_en <= 1'b1;
                    if (is_fp16)
                        sram_rd_addr <= r_src_base + r_row_src_off_q + {r_idx[14:0], 1'b0};
                    else
                        sram_rd_addr <= r_src_base + r_row_src_off_q + r_idx;
                end
                S_P2_READ_HI: begin
                    sram_rd_en   <= 1'b1;
                    sram_rd_addr <= r_src_base + r_row_src_off_q + {r_idx[14:0], 1'b0} + 16'd1;
                end
                default: ;
            endcase
        end
    end

    // ----------------------------------------------------------------
    // Pass 1: reduce_max control (INT8 only)
    // ----------------------------------------------------------------
    assign rmax_start     = ((state == S_IDLE && cmd_valid && cmd_dtype == 2'd0) ||
                            (state == S_ROW_INIT));   // INT8: running max restarts per row
    assign rmax_din_valid = (!is_fp16 && state == S_P1_FEED);

    // Apply causal mask: if position > causal_limit, feed -128 (INT8) or -inf (FP16)
    logic signed [7:0] masked_input;
    always_comb begin
        if (r_causal_mask_en && r_idx > r_row_limit)
            masked_input = -8'sd128;
        else
            masked_input = signed'(sram_rd_data);
    end

    assign rmax_din      = masked_input;
    assign rmax_din_last = (!is_fp16 && state == S_P1_FEED) && (r_idx == r_length - 16'd1);

    // ----------------------------------------------------------------
    // FP16 causal-masked input value
    // Uses fp16_assembled (combinational) for immediate availability
    // during S_P1_FEED and S_P2_EXP
    // ----------------------------------------------------------------
    logic [15:0] fp16_masked_input;
    always_comb begin
        if (r_causal_mask_en && r_idx > r_row_limit)
            fp16_masked_input = 16'hFC00;  // -inf in FP16
        else
            fp16_masked_input = fp16_assembled;
    end

    // ----------------------------------------------------------------
    // Pass 2: exp + sum
    // ----------------------------------------------------------------
    // INT8: Subtract max and apply scale, then feed to exp LUT
    logic signed [15:0] scaled_diff;
    logic signed [7:0]  exp_input;

    // stage 1 (S_P2_EXP): d = clamp(x - max); masked positions flagged
    // stage 2 (S_P2_EXP_SC): scaled = clamp((d * scale) >>> 8), scale in Q8.8;
    //         scale = 256 gives scaled == d exactly (legacy behaviour)
    logic signed [31:0] scaled_product;
    logic signed [7:0]  exp_d;        // stage 1 result: clamp(x - max)

    always_comb begin
        scaled_diff = 16'(signed'(masked_input)) - 16'(signed'(r_max_val));
        if (scaled_diff < -16'sd128)
            exp_d = -8'sd128;
        else if (scaled_diff > 16'sd127)
            exp_d = 8'sd127;
        else
            exp_d = scaled_diff[7:0];
        // stage 2: scale the registered difference
        scaled_product = ($signed({{24{r_d_q[7]}}, r_d_q}) * $signed({16'b0, r_scale_factor})) >>> 8;
        if (scaled_product < -32'sd128)
            exp_input = -8'sd128;
        else if (scaled_product > 32'sd127)
            exp_input = 8'sd127;
        else
            exp_input = scaled_product[7:0];
    end

    // Drive INT8 exp LUT address during pass 2
    logic [7:0] r_exp_in_q;   // INT8 exp index, registered (SRAM output not in the LUT address path)
    assign exp_addr = (!is_fp16 && state == S_P2_EXP_I8) ? r_exp_in_q : 8'd0;

    // FP16 exp LUT: compute diff = x - max, use upper 8 bits as index
    // FP16 pass 2 pipeline registers (stage 1 results, see fp16_add_stage1)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_exp_in_q   <= '0;
            r_sc_s1      <= '0;
            r_fp16_scaled_q <= 16'h0000;
            r_masked_q   <= 1'b0;
            r_d_q        <= 8'sd0;
            r_s1_sub     <= '0;
            r_s1_sum     <= '0;
            r_fp16_diff_q <= 16'h0000;
            r_exp_fp16_q <= 16'h0000;
        end else begin
            if (is_fp16 && state == S_P2_EXP)
                r_fp16_in_q <= fp16_masked_input;                 // register the SRAM bytes first
            if (!is_fp16 && state == S_P2_EXP) begin
                r_d_q      <= exp_d;                           // register x - max first
                r_masked_q <= r_causal_mask_en && (r_idx > r_row_limit);
            end
            if (!is_fp16 && state == S_P2_EXP_SC)
                r_exp_in_q <= exp_input;                        // scaled difference (one multiply per cycle)
            if (is_fp16 && state == S_P2_EXP_SC1)
                r_sc_s1 <= fp16_mul_stage1(r_fp16_diff_q, r_scale_fp16);   // diff * scale, stage 1
            if (is_fp16 && state == S_P2_EXP_SC2)
                r_fp16_scaled_q <= fp16_mul_stage2(r_sc_s1);                // diff * scale, stage 2
            if (is_fp16 && state == S_P2_EXP_S1)
                r_s1_sub <= fp16_add_stage1(r_fp16_in_q, r_max_val_fp16 ^ 16'h8000);   // x - max
            if (is_fp16 && state == S_P2_EXP_IDX)
                r_s2a_sub <= fp16_add_stage2a(r_s1_sub);
            if (is_fp16 && state == S_P2_EXP_IDX2)
                r_fp16_diff_q <= fp16_add_stage2b(r_s2a_sub);
            if (is_fp16 && state == S_P2_EXP_ADD)
                r_exp_fp16_q <= exp_fp16_data;                 // LUT output registered first
            if (is_fp16 && state == S_P2_EXP_ADD2)
                r_s1_sum     <= fp16_add_stage1(r_sum_val_fp16, r_exp_fp16_q);
        end
    end

    // fp16_diff is computed combinationally for use in S_P2_EXP
    always_comb begin
        if (is_fp16)
            fp16_diff = fp16_sub(fp16_masked_input, r_max_val_fp16);
        else
            fp16_diff = 16'h0000;
    end

    // Drive FP16 exp LUT address: upper 8 bits of the registered difference
    assign exp_fp16_addr = (is_fp16 && state == S_P2_EXP_LUT) ?
                          (r_scale_identity ? r_fp16_diff_q[15:8] : r_fp16_scaled_q[15:8]) : 8'd0;

    // reduce_sum control (INT8 only)
    assign rsum_start     = (!is_fp16 && state == S_P1_WAIT && rmax_valid);
    // Masked positions contribute 0 to the sum.  The last element of a row
    // is still presented (as 0) when it is masked, so that the reduce_sum
    // "last" flag always arrives and sum_valid is produced.
    assign rsum_din_last  = (!is_fp16 && state == S_P2_FEED) && (r_idx == r_length - 16'd1);
    assign rsum_din_valid = (!is_fp16 && state == S_P2_FEED) && (!r_masked_q || rsum_din_last);
    assign rsum_din       = r_masked_q ? 16'sd0 : 16'(signed'(exp_data));  // exp output is Q8.8

    // Write exp values to scratch SRAM during pass 2
    // INT8: write exp_data (16-bit Q8.8)
    // FP16: write exp_fp16_data (16-bit FP16)
    always_comb begin
        scratch_wr_en   = (state == S_P2_FEED);
        scratch_wr_addr = r_idx;
        if (is_fp16)
            scratch_wr_data = r_exp_fp16_q;   // latched exp value (pipelined pass 2)
        else
            scratch_wr_data = r_masked_q ? 16'd0 : exp_data;   // masked positions: exactly 0
    end

    // ----------------------------------------------------------------
    // Pass 3: normalize
    // ----------------------------------------------------------------
    // Reciprocal index
    // INT8: 12-bit index (Q8.8 sum + 8) >> 4, i.e. the sum in units of 1/16
    //      with rounding; sum >= 256 so the index is always >= 16
    // FP16: 10-bit mantissa field of the FP16 sum into recip_fp16_lut
    always_comb begin
        recip_addr_fp16 = r_sum_val_fp16[9:0];                                   // mantissa of the FP16 sum
        recip_addr12 = r_sum_val[15:4] + (r_sum_val[3] ? 12'd1 : 12'd0);   // (sum + 8) >> 4
    end

    // Read scratch values during pass 3
    assign scratch_rd_en   = (state == S_P3_READ);
    assign scratch_rd_addr = r_idx;

    // ----------------------------------------------------------------
    // INT8 normalize: out = round(128 * exp / sum)
    //   recip = round(2^20 / sum)  (recip_lut12, 12-bit index)
    //   exp (Q8.8, <= 256) * recip (<= 4096)  < 2^20
    //   out = min(127, (exp * recip + 2^12) >> 13)   (round to nearest)
    // The product is registered first (DSP output); the rounded shift and
    // the clamp happen in the following cycle (S_P3_INT8_WR).
    // ----------------------------------------------------------------
    logic [31:0] r_norm_product_q;
    logic [31:0] r_norm_rounded;
    logic [7:0]  norm_result_q;
    always_comb begin
        r_norm_rounded = (r_norm_product_q + 32'd4096) >> 13;   // (exp*recip + 2^12) / 2^13
        if (r_norm_rounded > 32'd127)
            norm_result_q = 8'd127;                              // clamp to [0, 127]
        else
            norm_result_q = r_norm_rounded[7:0];
    end
    logic [15:0] r_scr_q;   // scratch value, registered before the multiply
    always_ff @(posedge clk) begin
        if (state == S_P3_NORM)
            r_scr_q <= scratch_rd_data;
        if (!is_fp16 && state == S_P3_NORM_IN)
            r_norm_product_q <= 32'(r_scr_q) * 32'(r_recip_val);
    end

    // ----------------------------------------------------------------
    // FP16 normalize: out = scratch_val * recip_fp16
    // Both are FP16, result is FP16
    // ----------------------------------------------------------------
    fp16_mul_s1_t r_mul_s1;      // stage 1 of the normalisation multiply
    always_comb begin
        fp16_norm_result = r_fp16_norm_out;   // registered result (pipelined multiply)
    end

    // ----------------------------------------------------------------
    // Latch the FP16 norm result so it persists into S_P3_WRITE_HI
    // scratch_rd_data is only valid during S_P3_NORM (1 cycle after
    // S_P3_READ), so we must register the result for the high byte write.
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (is_fp16 && state == S_P3_NORM_IN)
            r_mul_s1 <= fp16_mul_stage1(r_scr_q, r_recip_val_fp16);
        if (is_fp16 && state == S_P3_NORM_S1)
            r_fp16_norm_out <= fp16_mul_stage2(r_mul_s1);
    end

    // ----------------------------------------------------------------
    // SRAM write port control
    // INT8: single byte write during S_P3_NORM
    // FP16: low byte during S_P3_NORM, high byte during S_P3_WRITE_HI
    //       (high byte uses registered r_fp16_norm_out since scratch_rd_data
    //        is no longer valid in S_P3_WRITE_HI)
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_wr_en   <= 1'b0;
            sram_wr_addr <= 16'd0;
            sram_wr_data <= 8'd0;
        end else begin
            // one-cycle pulses: issued in the issue state, on the SRAM in the next
            sram_wr_en <= 1'b0;
            if (!is_fp16 && state == S_P3_INT8_WR) begin
                // INT8: write the registered, clamped product
                sram_wr_en   <= 1'b1;
                sram_wr_addr <= r_dst_base + r_row_dst_off_q + r_idx;
                sram_wr_data <= norm_result_q;
            end else if (is_fp16 && state == S_P3_NORM_S2) begin
                // FP16: low byte from the registered normalised value
                sram_wr_en   <= 1'b1;
                sram_wr_addr <= r_dst_base + r_row_dst_off_q + {r_idx[14:0], 1'b0};   // idx*2
                sram_wr_data <= r_fp16_norm_out[7:0];
            end else if (is_fp16 && state == S_P3_NORM_S3) begin
                // FP16: high byte
                sram_wr_en   <= 1'b1;
                sram_wr_addr <= r_dst_base + r_row_dst_off_q + {r_idx[14:0], 1'b0} + 16'd1;  // idx*2+1
                sram_wr_data <= r_fp16_norm_out[15:8];
            end
        end
    end

    // ----------------------------------------------------------------
    // Status and handshake
    // ----------------------------------------------------------------
    assign cmd_ready = (state == S_IDLE);
    assign busy      = (state != S_IDLE);
    assign done      = (state == S_DONE);

endmodule
