// =============================================================================
// gelu_engine.sv - GELU activation engine wrapper
// Reads int8 from SRAM, applies gelu_lut, writes int8 back.
// One element per cycle. FSM: IDLE -> PROCESS -> DONE
// =============================================================================
import npu_pkg::*;
import fixed_pkg::*;

module gelu_engine (
    input  logic               clk,
    input  logic               rst_n,

    // Command interface
    input  logic               cmd_valid,
    output logic               cmd_ready,
    input  logic [15:0]        length,       // number of elements
    input  logic [15:0]        src_base,     // SRAM read base address
    input  logic [15:0]        dst_base,     // SRAM write base address
    input  logic               silu_mode,    // 1 = SiLU LUT, 0 = GELU LUT

    // SRAM read port
    output logic               sram_rd_en,
    output logic [15:0]        sram_rd_addr,
    input  logic [DATA_W-1:0]  sram_rd_data,

    // SRAM write port
    output logic               sram_wr_en,
    output logic [15:0]        sram_wr_addr,
    output logic [DATA_W-1:0]  sram_wr_data,

    // Status
    output logic               busy,
    output logic               done
);

    // ----------------------------------------------------------------
    // FSM States
    // ----------------------------------------------------------------
    typedef enum logic [2:0] {
        S_IDLE,
        S_READ,       // Issue SRAM read (registered port outputs)
        S_LUT_WAIT,   // Read on the SRAM, data valid next cycle
        S_LUT_READ,   // Latch the SRAM byte (feeds the LUT)
        S_LUT,        // LUT latency (registered LUT)
        S_LUT2,       // LUT output valid: issue the write (registered port outputs)
        S_WRITE,      // Write on the SRAM, advance the index
        S_DONE
    } state_t;

    state_t state, state_nxt;

    // ----------------------------------------------------------------
    // Registered command parameters
    // ----------------------------------------------------------------
    logic [15:0] r_length, r_src_base, r_dst_base;
    logic [15:0] r_idx;

    // ----------------------------------------------------------------
    // LUT signals
    // ----------------------------------------------------------------
    logic [7:0]  lut_addr;
    logic [7:0]  lut_data;
    logic [7:0]  gelu_lut_out;
    logic [7:0]  silu_lut_out;
    logic        r_silu_mode;

    // Pipeline register
    logic [7:0]  p_rd_data;

    // ----------------------------------------------------------------
    // GELU and SiLU LUT instantiations
    // ----------------------------------------------------------------
    gelu_lut u_gelu_lut (
        .clk      (clk),
        .addr     (lut_addr),
        .data_out (gelu_lut_out)
    );

    silu_lut u_silu_lut (
        .clk      (clk),
        .addr     (lut_addr),
        .data_out (silu_lut_out)
    );

    // Mux LUT output based on SiLU mode
    assign lut_data = r_silu_mode ? silu_lut_out : gelu_lut_out;

    // ----------------------------------------------------------------
    // FSM transition
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) state <= S_IDLE;
        else        state <= state_nxt;

    always_comb begin
        state_nxt = state;
        case (state)
            S_IDLE:     if (cmd_valid) state_nxt = S_READ;
            S_READ:     state_nxt = S_LUT_WAIT;    // request on the SRAM next cycle
            S_LUT_WAIT: state_nxt = S_LUT_READ;    // SRAM data valid next cycle
            S_LUT_READ: state_nxt = S_LUT;         // LUT output next cycle
            S_LUT:      state_nxt = S_LUT2;        // LUT output next cycle
            S_LUT2:     state_nxt = S_WRITE;       // write lands next cycle
            S_WRITE: begin
                if (r_idx == r_length - 16'd1)
                    state_nxt = S_DONE;
                else
                    state_nxt = S_READ;
            end
            S_DONE:     state_nxt = S_IDLE;
            default:    state_nxt = S_IDLE;
        endcase
    end

    // ----------------------------------------------------------------
    // Command capture
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_length    <= '0;
            r_src_base  <= '0;
            r_dst_base  <= '0;
            r_silu_mode <= '0;
        end else if (state == S_IDLE && cmd_valid) begin
            r_length    <= length;
            r_src_base  <= src_base;
            r_dst_base  <= dst_base;
            r_silu_mode <= silu_mode;
        end
    end

    // ----------------------------------------------------------------
    // Element index counter
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n)
            r_idx <= '0;
        else if (state == S_IDLE && cmd_valid)
            r_idx <= '0;
        else if (state == S_WRITE && state_nxt == S_READ)
            r_idx <= r_idx + 16'd1;

    // ----------------------------------------------------------------
    // Latch SRAM read data
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (state == S_LUT_READ)
            p_rd_data <= sram_rd_data;      // SRAM byte valid in S_LUT_READ
    end

    // ----------------------------------------------------------------
    // SRAM read control - issued during S_READ
    // ----------------------------------------------------------------
    // SRAM port outputs are registered: the read is issued in S_READ and is
    // on the SRAM in S_LUT_WAIT; the LUT (registered) output is valid in
    // S_LUT2, where the write is issued; it is on the SRAM in S_WRITE.  No
    // engine logic sits on the shared SRAM port pins.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_rd_en   <= 1'b0;
            sram_rd_addr <= '0;
            sram_wr_en   <= 1'b0;
            sram_wr_addr <= '0;
            sram_wr_data <= '0;
        end else begin
            sram_rd_en <= 1'b0;
            sram_wr_en <= 1'b0;
            if (state == S_READ) begin
                sram_rd_en   <= 1'b1;
                sram_rd_addr <= r_src_base + r_idx;
            end
            if (state == S_LUT2) begin
                sram_wr_en   <= 1'b1;
                sram_wr_addr <= r_dst_base + r_idx;
                sram_wr_data <= lut_data;
            end
        end
    end

    // ----------------------------------------------------------------
    // Status and handshake
    // ----------------------------------------------------------------
    assign cmd_ready = (state == S_IDLE);
    assign busy      = (state != S_IDLE);
    assign done      = (state == S_DONE);

    // LUT input is the registered SRAM byte
    assign lut_addr = p_rd_data;

endmodule
