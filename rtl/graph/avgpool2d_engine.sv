// =============================================================================
// avgpool2d_engine.sv - 2D Average Pooling engine
// Computes AvgPool2D on INT8 NCHW data in SRAM
// FSM: AP_IDLE -> AP_READ -> AP_SRAM_WAIT -> AP_ACCUM -> (loop kh*kw) -> AP_WRITE -> (next pixel or AP_DONE)
// For each output pixel: accumulate kh*kw input elements, compute mean, write INT8 result
// =============================================================================
`default_nettype none

module avgpool2d_engine #(
    parameter int SRAM0_AW = 16
) (
    input  wire                     clk,
    input  wire                     rst_n,

    // -- Command interface ----------------------------------------------------
    input  wire                     cmd_valid,
    input  wire  [15:0]             cmd_src_base,   // SRAM base of input [N,C,H,W]
    input  wire  [15:0]             cmd_dst_base,   // SRAM base of output [N,C,out_h,out_w]
    input  wire  [15:0]             cmd_C,          // number of channels
    input  wire  [15:0]             cmd_H,          // input height
    input  wire  [15:0]             cmd_W,          // input width
    input  wire  [7:0]              cmd_kh,         // kernel height
    input  wire  [7:0]              cmd_kw,         // kernel width
    input  wire  [7:0]              cmd_sh,         // stride height
    input  wire  [7:0]              cmd_sw,         // stride width

    // -- SRAM0 read port ------------------------------------------------------
    output logic                    sram_rd_en,
    output logic [SRAM0_AW-1:0]    sram_rd_addr,
    input  wire  [7:0]              sram_rd_data,

    // -- SRAM0 write port -----------------------------------------------------
    output logic                    sram_wr_en,
    output logic [SRAM0_AW-1:0]    sram_wr_addr,
    output logic [7:0]             sram_wr_data,

    // -- Status ---------------------------------------------------------------
    output logic                    busy,
    output logic                    done
);

    // =========================================================================
    // FSM states
    // =========================================================================
    typedef enum logic [3:0] {
        AP_IDLE      = 4'd0,
        AP_READ      = 4'd1,
        AP_SRAM_WAIT = 4'd2,
        AP_ACCUM     = 4'd3,
        AP_ACCUM2    = 4'd11,  // accumulate the registered value (SRAM output not in the adder)
        AP_WRITE     = 4'd4,
        AP_DONE      = 4'd5,
        AP_SETUP_Y   = 4'd6,   // out_h = (H - kh) / sh + 1, multi-cycle divider
        AP_SETUP_X   = 4'd7,   // out_w = (W - kw) / sw + 1
        AP_DIV       = 4'd8,   // mean = (acc + area/2) / area
        AP_PIX_INIT  = 4'd9,   // per output pixel: oh*sh, ow*sw (registered)
        AP_PIX_INIT2 = 4'd10   // per output pixel: row/col offsets (one multiply each)
    } ap_state_t;

    ap_state_t r_state, w_state;

    // =========================================================================
    // Internal registers - latched command parameters
    // =========================================================================
    logic [15:0]           r_src_base;
    logic [15:0]           r_dst_base;
    logic [15:0]           r_C;
    logic [15:0]           r_H;
    logic [15:0]           r_W;
    logic [7:0]            r_kh;
    logic [7:0]            r_kw;
    logic [7:0]            r_sh;
    logic [7:0]            r_sw;

    // Precomputed dimensions
    logic [15:0]           r_out_h;
    logic [15:0]           r_out_w;
    logic [15:0]           r_channel_stride;       // H * W
    logic [15:0]           r_out_channel_stride;   // out_h * out_w
    logic [15:0]           r_pool_area;            // kh * kw

    // Loop counters
    logic [15:0]           r_c;    // channel counter
    logic [15:0]           r_oh;   // output height counter
    logic [15:0]           r_ow;   // output width counter
    logic [15:0]           r_ky;   // kernel y counter
    logic [15:0]           r_kx;   // kernel x counter

    // Accumulator
    logic signed [31:0]    r_acc;

    // =========================================================================
    // FSM next-state logic
    // =========================================================================
    // Mean computation and output dimensions use a multi-cycle divider: a
    // fabric '/' was the longest path of the whole kernel (23 ns at 300 MHz).
    logic        div_start, div_busy, div_done, div_wait;
    logic [31:0] div_quotient, div_dividend;
    logic [15:0] div_divisor;
    logic [15:0] r_div_a, r_div_b;          // setup dividends: H - kh, W - kw
    logic [15:0] r_oh_sh_q, r_ow_sw_q;      // oh*sh, ow*sw for the current pixel
    logic [7:0]  r_val_q;                  // SRAM value, registered before the accumulate
    logic [15:0] r_row_q, r_col_q;          // (oh*sh + ky)*W and ow*sw + kx (registered)
    logic [15:0] r_c_out_q, r_oh_out_q;      // c * out_channel_stride and oh * out_w (registered)
    logic [15:0] r_c_base_q;               // c * channel_stride (registered)
    logic signed [31:0] w_mean;
    logic signed [31:0] w_sum;              // acc + area/2 (signed)
    logic        r_sum_neg;                 // the sum was negative: negate the quotient
    logic [31:0] w_sum_abs;

    assign w_sum        = r_acc + $signed({16'd0, r_pool_area[15:1]});   // rounding bias area/2
    assign w_sum_abs    = w_sum[31] ? (~w_sum + 32'd1) : w_sum;
    assign div_dividend = (r_state == AP_DIV)   ? w_sum_abs
                        : (r_state == AP_SETUP_X) ? {16'd0, r_div_b}
                        :                          {16'd0, r_div_a};
    assign div_divisor  = (r_state == AP_DIV)   ? r_pool_area
                        : (r_state == AP_SETUP_X) ? r_sw : r_sh;
    assign div_start    = (r_state == AP_DIV || r_state == AP_SETUP_Y || r_state == AP_SETUP_X) && !div_busy && !div_wait;
    assign w_mean       = r_sum_neg ? -$signed(div_quotient) : $signed(div_quotient);

    div_seq #(.DW(32), .WW(16)) u_div (
        .clk      (clk),
        .rst_n    (rst_n),
        .start    (div_start),
        .dividend (div_dividend),
        .divisor  (div_divisor),
        .busy     (div_busy),
        .done     (div_done),
        .quotient (div_quotient)
    );

    always_comb begin
        w_state = r_state;
        case (r_state)
            AP_IDLE: begin
                if (cmd_valid)
                    w_state = AP_SETUP_Y;
            end
            AP_SETUP_Y: begin
                if (div_done) w_state = AP_SETUP_X;
            end
            AP_SETUP_X: begin
                if (div_done) w_state = AP_PIX_INIT;
            end
            AP_PIX_INIT:  w_state = AP_PIX_INIT2;
            AP_PIX_INIT2: w_state = AP_READ;
            AP_READ: begin
                // SRAM read issued this cycle; need 1 wait cycle for registered output
                w_state = AP_SRAM_WAIT;
            end
            AP_SRAM_WAIT: begin
                // SRAM registered output now valid at start of next state
                w_state = AP_ACCUM;
            end
            AP_ACCUM:  w_state = AP_ACCUM2;
            AP_ACCUM2: begin
                // r_ky / r_kx were advanced in AP_ACCUM: the kernel is done when ky has reached kh
                if (r_ky >= {8'd0, r_kh})
                    w_state = AP_DIV;    // kernel done, divide for the mean
                else
                    w_state = AP_READ;   // more kernel elements to read
            end
            AP_DIV: begin
                if (div_done) w_state = AP_WRITE;
            end
            AP_WRITE: begin
                // Write result, advance to next output pixel or finish
                // Determine if all output pixels are done after advancing
                // (logic handled in registered block; here we check next-pixel vs done)
                if (r_ow + 16'd1 >= r_out_w && r_oh + 16'd1 >= r_out_h && r_c + 16'd1 >= r_C)
                    w_state = AP_DONE;
                else
                    w_state = AP_PIX_INIT;
            end
            AP_DONE: begin
                w_state = AP_IDLE;
            end
            default: w_state = AP_IDLE;
        endcase
    end

    // =========================================================================
    // FSM registered outputs
    // =========================================================================

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_oh_sh_q <= 16'd0;
            r_c_out_q <= 16'd0;
            r_c_base_q <= 16'd0;
            r_oh_out_q <= 16'd0;
            r_ow_sw_q <= 16'd0;
            r_row_q   <= 16'd0;
            r_col_q   <= 16'd0;
            r_state             <= AP_IDLE;
            r_src_base          <= 16'h0000;
            r_dst_base          <= 16'h0000;
            r_C                 <= 16'h0000;
            r_H                 <= 16'h0000;
            r_W                 <= 16'h0000;
            r_kh                <= 8'h00;
            r_kw                <= 8'h00;
            r_sh                <= 8'h00;
            r_sw                <= 8'h00;
            r_out_h             <= 16'h0000;
            r_out_w             <= 16'h0000;
            r_channel_stride    <= 16'h0000;
            r_out_channel_stride <= 16'h0000;
            r_pool_area         <= 16'h0000;
            r_c                 <= 16'h0000;
            r_oh                <= 16'h0000;
            r_ow                <= 16'h0000;
            r_ky                <= 16'h0000;
            r_kx                <= 16'h0000;
            r_acc               <= 32'sh0000_0000;
            r_sum_neg           <= 1'b0;
            div_wait            <= 1'b0;
            sram_rd_en          <= 1'b0;
            sram_rd_addr        <= '0;
            sram_wr_en          <= 1'b0;
            sram_wr_addr        <= '0;
            sram_wr_data        <= 8'h00;
        end else begin
            r_state <= w_state;

            // Default: de-assert strobes
            sram_rd_en <= 1'b0;
            sram_wr_en <= 1'b0;

            case (r_state)
                AP_IDLE: begin
                    if (cmd_valid) begin
                        // Latch command parameters
                        r_src_base          <= cmd_src_base;
                        r_dst_base          <= cmd_dst_base;
                        r_C                 <= cmd_C;
                        r_H                 <= cmd_H;
                        r_W                 <= cmd_W;
                        r_kh                <= cmd_kh;
                        r_kw                <= cmd_kw;
                        r_sh                <= cmd_sh;
                        r_sw                <= cmd_sw;

                        // Output dimensions are divided in AP_SETUP_Y / AP_SETUP_X
                        r_div_a             <= cmd_H - {8'd0, cmd_kh};
                        r_div_b             <= cmd_W - {8'd0, cmd_kw};
                        r_channel_stride    <= cmd_H * cmd_W;
                        r_pool_area         <= {8'd0, cmd_kh} * {8'd0, cmd_kw};
                        div_wait            <= 1'b0;
                        // per-command start: derived address offsets start from zero
                        r_c_base_q <= 16'd0;
                        r_c_out_q  <= 16'd0;
                        r_oh_out_q <= 16'd0;

                        // Initialize counters
                        r_c  <= 16'h0000;
                        r_oh <= 16'h0000;
                        r_ow <= 16'h0000;
                        r_ky <= 16'h0000;
                        r_kx <= 16'h0000;

                        // Initialize accumulator
                        r_acc <= 32'sh0000_0000;
                    end
                end

                AP_SETUP_Y: begin
                    if (div_start)         div_wait <= 1'b1;
                    else if (div_done) begin
                        div_wait <= 1'b0;
                        r_out_h  <= div_quotient[15:0] + 16'd1;
                    end
                end

                AP_SETUP_X: begin
                    if (div_start)         div_wait <= 1'b1;
                    else if (div_done) begin
                        div_wait            <= 1'b0;
                        r_out_w             <= div_quotient[15:0] + 16'd1;
                        r_out_channel_stride <= r_out_h * (div_quotient[15:0] + 16'd1);
                    end
                end

                AP_DIV: begin
                    if (div_start) begin
                        div_wait  <= 1'b1;
                        r_sum_neg <= w_sum[31];
                    end else if (div_done)
                        div_wait  <= 1'b0;
                end

                AP_ACCUM2: begin
                    // Sign-extend INT8 to INT32 and accumulate the registered value
                    r_acc <= r_acc + $signed({{24{r_val_q[7]}}, r_val_q});
                end

                AP_PIX_INIT: begin
                    r_oh_sh_q <= r_oh * {8'd0, r_sh};
                    r_ow_sw_q <= r_ow * {8'd0, r_sw};
                end

                AP_PIX_INIT2: begin
                    r_row_q <= (r_oh_sh_q + r_ky) * r_W;
                    r_col_q <= r_ow_sw_q + r_kx;
                end

                AP_READ: begin
                    // Issue SRAM read for current kernel element
                    sram_rd_en   <= 1'b1;
                    // one multiply (c * stride) plus registered row/col offsets
                    sram_rd_addr <= r_src_base[SRAM0_AW-1:0]
                                  + r_c_base_q
                                  + r_row_q
                                  + r_col_q;
                end

                AP_SRAM_WAIT: begin
                    // Wait for SRAM synchronous read (registered output)
                    // sram_rd_data will be valid at start of next state (AP_ACCUM)
                end

                AP_ACCUM: begin
                    // SRAM data is registered here and accumulated in AP_ACCUM2
                    r_val_q <= sram_rd_data;

                    // Advance kernel position
                    if (r_kx + 16'd1 >= {8'd0, r_kw}) begin
                        r_kx <= 16'h0000;
                        r_ky <= r_ky + 16'd1;
                        r_row_q <= (r_oh_sh_q + (r_ky + 16'd1)) * r_W;
                        r_col_q <= r_ow_sw_q;
                        // If ky+1 >= kh, kernel traversal is done -> AP_WRITE (handled in next-state)
                    end else begin
                        r_kx <= r_kx + 16'd1;
                        r_col_q <= r_ow_sw_q + (r_kx + 16'd1);
                    end
                end

                AP_WRITE: begin
                    // Compute mean with rounding and saturate to INT8
                    sram_wr_en   <= 1'b1;
                    sram_wr_addr <= r_dst_base[SRAM0_AW-1:0]
                                  + r_c_out_q
                                  + r_oh_out_q
                                  + r_ow;

                    // Saturate mean to INT8 range [-128, 127]
                    if (w_mean > 32'sh0000_007F)
                        sram_wr_data <= 8'h7F;       // +127
                    else if (w_mean < -32'sh0000_0080)
                        sram_wr_data <= 8'h80;       // -128
                    else
                        sram_wr_data <= w_mean[7:0];

                    // Reset accumulator and kernel counters for next output pixel
                    r_acc <= 32'sh0000_0000;
                    r_ky  <= 16'h0000;
                    r_kx  <= 16'h0000;

                    // Advance output position: ow -> oh -> c
                    if (r_ow + 16'd1 >= r_out_w) begin
                        r_ow <= 16'h0000;
                        if (r_oh + 16'd1 >= r_out_h) begin
                            r_oh <= 16'h0000;
                            r_c  <= r_c + 16'd1;
                            r_c_out_q  <= (r_c + 16'd1) * r_out_channel_stride;   // one multiply, registered
                            r_c_base_q <= (r_c + 16'd1) * r_channel_stride;
                            r_oh_out_q <= 16'd0;
                            // If c+1 >= C, all done -> AP_DONE (handled in next-state)
                        end else begin
                            r_oh <= r_oh + 16'd1;
                            r_oh_out_q <= (r_oh + 16'd1) * r_out_w;              // one multiply, registered
                        end
                    end else begin
                        r_ow <= r_ow + 16'd1;
                    end
                end

                AP_DONE: begin
                    // Single-cycle done pulse, return to idle
                end

                default: ;
            endcase
        end
    end

    // =========================================================================
    // Status outputs
    // =========================================================================
    assign busy = (r_state != AP_IDLE);
    assign done = (r_state == AP_DONE);

endmodule

`default_nettype wire
