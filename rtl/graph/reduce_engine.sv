// =============================================================================
// reduce_engine.sv - Reduction engine for SUM/MAX/MEAN operations
// INT8 input, INT32 accumulator, INT8 output
// FSM: RE_IDLE → RE_OUTER_INIT → RE_READ → RE_ACCUM → RE_WRITE → RE_NEXT_OUTER → RE_DONE
// =============================================================================
`default_nettype none

module reduce_engine #(
    parameter int SRAM0_AW = 16
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // Command interface
    input  wire                     cmd_valid,
    input  wire  [7:0]              cmd_opcode,
    input  wire  [15:0]             cmd_src_base,
    input  wire  [15:0]             cmd_dst_base,
    input  wire  [15:0]             cmd_reduce_dim,
    input  wire  [15:0]             cmd_outer_count,

    // SRAM0 read port
    output logic                    sram_rd_en,
    output logic [SRAM0_AW-1:0]    sram_rd_addr,
    input  wire  [7:0]             sram_rd_data,

    // SRAM0 write port
    output logic                    sram_wr_en,
    output logic [SRAM0_AW-1:0]    sram_wr_addr,
    output logic [7:0]             sram_wr_data,

    // Status
    output logic                    busy,
    output logic                    done
);

    import graph_isa_pkg::*;

    typedef enum logic [3:0] {
        RE_IDLE,
        RE_OUTER_INIT,
        RE_READ,       // issue the read (registered outputs)
        RE_READ2,      // read on the SRAM
        RE_ACCUM,
        RE_DIV,        // MEAN: (acc + dim/2) / dim with the multi-cycle divider
        RE_ACCUM2,     // accumulate the registered value (SRAM output not in the adder path)
        RE_WRITE,      // issue the write (registered outputs)
        RE_WRITE2,     // write on the SRAM
        RE_NEXT_OUTER,
        RE_DONE
    } re_state_t;


    re_state_t state, state_next;

    // Registered command
    logic [7:0]  r_opcode;
    logic [15:0] r_src_base, r_dst_base;
    logic [15:0] r_reduce_dim, r_outer_count;

    // Loop counters
    logic [15:0] outer_idx;
    logic [15:0] r_outer_off_q;   // outer_idx * reduce_dim (registered, one multiply)
    logic [7:0]  r_val_q;         // value read from the SRAM (registered)
    logic [15:0] inner_idx;

    // Accumulator (INT32 for SUM/MEAN, INT8 for MAX)
    logic signed [31:0] acc;
    // Multi-cycle divider for REDUCE_MEAN (a fabric '/' was an 18 ns path)
    logic        div_start, div_busy, div_done, div_wait;
    logic [31:0] div_quotient, div_dividend;
    logic [15:0] div_divisor;
    logic signed [31:0] w_sum;
    logic        r_sum_neg;

    assign w_sum        = acc + $signed({16'd0, r_reduce_dim[15:1]});
    assign div_dividend = w_sum[31] ? (~w_sum + 32'd1) : w_sum;
    assign div_divisor  = r_reduce_dim;
    assign div_start    = (state == RE_DIV) && !div_busy && !div_wait;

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


    // Pipeline: data valid after 1-cycle SRAM read latency
    logic rd_valid;

    // =========================================================================
    // State register
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= RE_IDLE;
        else
            state <= state_next;
    end

    // =========================================================================
    // Next-state logic
    // =========================================================================
    always_comb begin
        state_next = state;
        case (state)
            RE_IDLE: begin
                if (cmd_valid)
                    state_next = RE_OUTER_INIT;
            end
            RE_OUTER_INIT: begin
                state_next = RE_READ;
            end
            RE_READ:  state_next = RE_READ2;
            RE_READ2: state_next = RE_ACCUM;
            RE_ACCUM: state_next = RE_ACCUM2;
            RE_ACCUM2: begin
                // inner_idx was incremented in RE_ACCUM: the last element is
                // done when it has reached reduce_dim
                if (inner_idx >= r_reduce_dim)
                    state_next = (r_opcode == OP_G_REDUCE_MEAN) ? RE_DIV : RE_WRITE;
                else
                    state_next = RE_READ;
            end
            RE_DIV: begin
                if (div_done) state_next = RE_WRITE;
            end
            RE_WRITE:  state_next = RE_WRITE2;
            RE_WRITE2: state_next = RE_NEXT_OUTER;
            RE_NEXT_OUTER: begin
                if (outer_idx >= r_outer_count - 16'd1)
                    state_next = RE_DONE;
                else
                    state_next = RE_OUTER_INIT;
            end
            RE_DONE: begin
                state_next = RE_IDLE;
            end
            default: state_next = RE_IDLE;
        endcase
    end

    // =========================================================================
    // Output logic
    // =========================================================================
    // Status (combinational); the SRAM port outputs are registered below so
    // that no engine logic sits directly on the shared SRAM port pins
    always_comb begin
        busy = (state != RE_IDLE);
        done = (state == RE_DONE);
    end

    // Write value for the current output element (small clamp/mux logic)
    logic [7:0] w_wr_value;
    always_comb begin
        automatic logic signed [31:0] result;
        case (r_opcode)
            OP_G_REDUCE_SUM: begin
                // partial sum saturated to INT8
                result = acc;
                if (result > 32'sd127)
                    w_wr_value = 8'sd127;
                else if (result < -32'sd128)
                    w_wr_value = -8'sd128;
                else
                    w_wr_value = result[7:0];
            end
            OP_G_REDUCE_MAX: w_wr_value = acc[7:0];
            OP_G_REDUCE_MEAN: begin
                // (acc + reduce_dim/2) / reduce_dim, computed by u_div
                result = r_sum_neg ? -$signed(div_quotient) : $signed(div_quotient);
                if (result > 32'sd127)
                    w_wr_value = 8'sd127;
                else if (result < -32'sd128)
                    w_wr_value = -8'sd128;
                else
                    w_wr_value = result[7:0];
            end
            default: w_wr_value = acc[7:0];
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_rd_en   <= 1'b0;
            sram_rd_addr <= '0;
            sram_wr_en   <= 1'b0;
            sram_wr_addr <= '0;
            sram_wr_data <= '0;
        end else begin
            // one-cycle pulses: issued in the issue state, on the SRAM in the next
            sram_rd_en <= 1'b0;
            sram_wr_en <= 1'b0;
            case (state)
                RE_READ: begin
                    sram_rd_en   <= 1'b1;
                    sram_rd_addr <= r_src_base[SRAM0_AW-1:0] + r_outer_off_q + inner_idx;
                end
                RE_WRITE: begin
                    sram_wr_en   <= 1'b1;
                    sram_wr_addr <= r_dst_base[SRAM0_AW-1:0] + outer_idx;
                    sram_wr_data <= w_wr_value;
                end
                default: ;
            endcase
        end
    end

    // =========================================================================
    // Sequential logic
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_sum_neg <= 1'b0;
            div_wait  <= 1'b0;
            r_opcode      <= '0;
            r_src_base    <= '0;
            r_dst_base    <= '0;
            r_reduce_dim  <= '0;
            r_outer_count <= '0;
            outer_idx     <= '0;
            inner_idx     <= '0;
            acc           <= '0;
            rd_valid      <= 1'b0;
        end else begin
            rd_valid <= 1'b0;

            case (state)
                RE_IDLE: begin
                    if (cmd_valid) begin
                        r_opcode      <= cmd_opcode;
                        r_src_base    <= cmd_src_base;
                        r_dst_base    <= cmd_dst_base;
                        r_reduce_dim  <= cmd_reduce_dim;
                        r_outer_count <= cmd_outer_count;
                        outer_idx     <= '0;
                    end
                end

                RE_OUTER_INIT: begin
                    inner_idx <= '0;
                    r_outer_off_q <= outer_idx * r_reduce_dim;   // one multiply, registered
                    // Initialize accumulator based on opcode
                    case (r_opcode)
                        OP_G_REDUCE_MAX: acc <= -32'sd128; // min INT8
                        default:         acc <= 32'sd0;
                    endcase
                end

                RE_READ: begin
                    // SRAM read issued combinationally; data available next cycle
                    rd_valid <= 1'b1;
                end

                RE_DIV: begin
                    if (div_start) begin
                        div_wait  <= 1'b1;
                        r_sum_neg <= w_sum[31];
                    end else if (div_done) begin
                        div_wait  <= 1'b0;
                    end
                end

                RE_ACCUM: begin
                    // sram_rd_data contains the read value (1-cycle latency); it is
                    // registered here and accumulated in RE_ACCUM2
                    r_val_q <= sram_rd_data;
                    inner_idx <= inner_idx + 16'd1;
                end

                RE_ACCUM2: begin
                    begin
                        automatic logic signed [7:0] val = $signed(r_val_q);
                        case (r_opcode)
                            OP_G_REDUCE_SUM,
                            OP_G_REDUCE_MEAN: acc <= acc + {{24{val[7]}}, val};
                            OP_G_REDUCE_MAX: begin
                                if ($signed({{24{val[7]}}, val}) > acc)
                                    acc <= $signed({{24{val[7]}}, val});
                            end
                            default: acc <= acc + {{24{val[7]}}, val};
                        endcase
                    end
                end

                RE_NEXT_OUTER: begin
                    outer_idx <= outer_idx + 16'd1;
                end

                default: ;
            endcase
        end
    end

endmodule

`default_nettype wire
