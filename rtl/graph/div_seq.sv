// =============================================================================
// div_seq.sv - Multi-cycle unsigned integer divider (restoring, 1 bit/cycle)
// Used by the operator engines in place of fabric '/' operators, which
// synthesize to 20+ ns carry chains at 300 MHz.
//   start        : latch dividend/divisor, run for DW cycles
//   done         : one-cycle pulse, quotient valid (unsigned floor division)
// =============================================================================
`timescale 1ns/1ps

module div_seq #(
    parameter int DW = 32,     // dividend / quotient width
    parameter int WW = 16      // divisor width (WW <= DW)
) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             start,
    input  wire [DW-1:0]    dividend,
    input  wire [WW-1:0]    divisor,
    output logic            busy,
    output logic            done,
    output logic [DW-1:0]   quotient
);
    logic [DW-1:0]   rem_q, quo_q, dvd_q;
    logic [DW-1:0]   dvs_q;
    logic [5:0]      cnt_q;
    logic [DW-1:0]   trial;
    logic            ge;

    assign trial = {rem_q[DW-2:0], dvd_q[DW-1]};
    assign ge    = (trial >= dvs_q);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy     <= 1'b0;
            done     <= 1'b0;
            rem_q    <= '0;
            quo_q    <= '0;
            dvd_q    <= '0;
            dvs_q    <= '0;
            cnt_q    <= '0;
        end else begin
            done <= 1'b0;
            if (start) begin
                dvd_q <= dividend;
                dvs_q <= {{(DW-WW){1'b0}}, divisor};
                rem_q <= '0;
                quo_q <= '0;
                cnt_q <= DW[5:0] - 6'd1;
                busy  <= 1'b1;
            end else if (busy) begin
                dvd_q <= {dvd_q[DW-2:0], 1'b0};
                if (ge) begin
                    rem_q <= trial - dvs_q;
                    quo_q <= {quo_q[DW-2:0], 1'b1};
                end else begin
                    rem_q <= trial;
                    quo_q <= {quo_q[DW-2:0], 1'b0};
                end
                if (cnt_q == 6'd0) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end else begin
                    cnt_q <= cnt_q - 6'd1;
                end
            end
        end
    end

    assign quotient = quo_q;
endmodule
