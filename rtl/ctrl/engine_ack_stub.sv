// ===========================================================================
//  engine_ack_stub -- placeholder engine for the graph-mode command ports.
//
//  Accepts a command (cmd_valid), holds busy for LATENCY cycles and then
//  returns a one-cycle done pulse, so the graph dispatcher can advance
//  through opcodes whose engines are not implemented in this build yet.
//  No data is moved.
// ===========================================================================
`default_nettype none
module engine_ack_stub #(
    parameter int LATENCY = 8
) (
    input  wire clk,
    input  wire rst_n,
    input  wire cmd_valid,
    output wire busy,
    output wire done
);
    localparam int W = (LATENCY < 2) ? 1 : $clog2(LATENCY + 1);
    logic          active;
    logic [W-1:0]  cnt;
    logic          done_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active <= 1'b0;
            cnt    <= '0;
            done_r <= 1'b0;
        end else begin
            done_r <= 1'b0;
            if (!active) begin
                if (cmd_valid) begin
                    active <= 1'b1;
                    cnt    <= W'(LATENCY);
                end
            end else if (cnt == '0) begin
                active <= 1'b0;
                done_r <= 1'b1;
            end else begin
                cnt <= cnt - 1'b1;
            end
        end
    end
    assign busy = active;
    assign done = done_r;
endmodule
`default_nettype wire
