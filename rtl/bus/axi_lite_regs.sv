// ===========================================================================
//  AXI4-Lite Slave Register Bank for NPU Control/Status
//
//  Implements full AXI4-Lite write and read protocol with:
//    - CTRL register: START bit auto-clears after 1 cycle (pulse),
//      SOFT_RESET bit holds asserted for 4 cycles then auto-clears.
//    - STATUS register: read-only, driven by external done/busy/error inputs.
//    - All other registers: standard read-write with reset defaults of 0.
//
//  Fully synthesizable -- no delays.
// ===========================================================================
module axi_lite_regs
    import npu_pkg::*;
    import axi_types_pkg::*;
(
    input  logic                      clk,
    input  logic                      rst_n,

    // -----------------------------------------------------------------------
    //  AXI4-Lite slave interface
    // -----------------------------------------------------------------------
    // Write-address channel
    input  logic [LITE_ADDR_W-1:0]    s_axil_awaddr,
    input  logic                      s_axil_awvalid,
    output logic                      s_axil_awready,

    // Write-data channel
    input  logic [LITE_DATA_W-1:0]    s_axil_wdata,
    input  logic [LITE_STRB_W-1:0]    s_axil_wstrb,
    input  logic                      s_axil_wvalid,
    output logic                      s_axil_wready,

    // Write-response channel
    output logic [1:0]                s_axil_bresp,
    output logic                      s_axil_bvalid,
    input  logic                      s_axil_bready,

    // Read-address channel
    input  logic [LITE_ADDR_W-1:0]    s_axil_araddr,
    input  logic                      s_axil_arvalid,
    output logic                      s_axil_arready,

    // Read-data channel
    output logic [LITE_DATA_W-1:0]    s_axil_rdata,
    output logic [1:0]                s_axil_rresp,
    output logic                      s_axil_rvalid,
    input  logic                      s_axil_rready,

    // -----------------------------------------------------------------------
    //  Status inputs (directly drive the read-only STATUS register)
    // -----------------------------------------------------------------------
    input  logic                      done_i,
    input  logic                      busy_i,
    input  logic                      error_i,

    // -----------------------------------------------------------------------
    //  Register value outputs
    // -----------------------------------------------------------------------
    output logic [31:0]               ctrl_o,
    output logic [31:0]               status_o,
    output logic [31:0]               ucode_base_o,
    output logic [31:0]               ucode_len_o,
    output logic [31:0]               ddr_base_act_o,
    output logic [31:0]               ddr_base_wgt_o,
    output logic [31:0]               ddr_base_kv_o,
    output logic [31:0]               ddr_base_out_o,
    output logic [31:0]               model_hidden_o,
    output logic [31:0]               model_heads_o,
    output logic [31:0]               model_head_dim_o,
    output logic [31:0]               seq_len_o,
    output logic [31:0]               token_idx_o,
    output logic [31:0]               debug_ctrl_o,
    output logic [31:0]               exec_mode_o,
    // Graph mode loader image location (HBM byte addresses / byte lengths)
    output logic [31:0]               prog_addr_o,
    output logic [31:0]               prog_len_o,
    output logic [31:0]               td_addr_o,
    output logic [31:0]               td_len_o,
    // Graph mode performance counters (read-only)
    input  logic [31:0]               perf_total_i,
    input  logic [31:0]               perf_gemm_i,
    input  logic [31:0]               perf_softmax_i,
    input  logic [31:0]               perf_dma_i,
    input  logic [31:0]               perf_reduce_i,
    input  logic [31:0]               perf_math_i,
    input  logic [31:0]               perf_gather_i,
    input  logic [31:0]               perf_slice_i,
    input  logic [31:0]               perf_concat_i,
    input  logic [31:0]               perf_avgpool_i,
    input  logic [31:0]               perf_ew_i,
    input  logic [31:0]               perf_overlap_i,
    input  logic [31:0]               perf_stall_i,

    // -----------------------------------------------------------------------
    //  Microcode load port (host writes 128-bit words into the ucode SRAM)
    // -----------------------------------------------------------------------
    output logic                      uc_wr_en_o,
    output logic [9:0]                uc_wr_addr_o,
    output logic [127:0]              uc_wr_data_o,

    // -----------------------------------------------------------------------
    //  GEMM debug SRAM port (TNP-004a)
    // -----------------------------------------------------------------------
    output logic [15:0]               gemm_saddr_o,
    output logic [7:0]                gemm_sdata_o,
    input  logic [7:0]                gemm_srdata_i,   // SRAM read data, 1 cycle after gemm_srd_o
    output logic                      gemm_swr_o,      // 1-cycle pulse: write SDATA at SADDR
    output logic                      gemm_srd_o,      // 1-cycle pulse: read SADDR
    input  logic                      gemm_srd_ok_i,   // 0 = the read was dropped (GEMM/DMA busy): SRDATA keeps its value

    // -----------------------------------------------------------------------
    //  Graph Mode status inputs (read-only)
    // -----------------------------------------------------------------------
    input  logic [31:0]               graph_status_i,
    input  logic [31:0]               graph_pc_i,
    input  logic [31:0]               graph_last_op_i,

    // -----------------------------------------------------------------------
    //  Derived control outputs
    // -----------------------------------------------------------------------
    output logic                      start_pulse_o,
    output logic                      soft_reset_o
);

    // =======================================================================
    //  Internal register storage
    // =======================================================================
    logic [31:0] reg_ctrl;
    logic [31:0] reg_ucode_base;
    logic [31:0] reg_ucode_len;
    logic [31:0] reg_ddr_base_act;
    logic [31:0] reg_ddr_base_wgt;
    logic [31:0] reg_ddr_base_kv;
    logic [31:0] reg_ddr_base_out;
    logic [31:0] reg_model_hidden;
    logic [31:0] reg_model_heads;
    logic [31:0] reg_model_head_dim;
    logic [31:0] reg_seq_len;
    logic [31:0] reg_token_idx;
    logic [31:0] reg_debug_ctrl;
    logic [31:0] reg_exec_mode;
    logic [31:0] reg_prog_addr, reg_prog_len, reg_td_addr, reg_td_len;
    logic [31:0] reg_ucode_wdata0, reg_ucode_wdata1, reg_ucode_wdata2, reg_ucode_wdata3;
    logic [31:0] reg_ucode_waddr;
    logic        uc_wr_en_r;
    logic [31:0] reg_gemm_saddr, reg_gemm_sdata, reg_gemm_srdata;
    logic        gemm_swr_r, gemm_srd_r, gemm_srd_d, gemm_srd_ok_d;
    logic        gemm_sinc_r, gemm_sinc_d;
    logic [31:0] gemm_saddr_w, gemm_sdata_w;

    // Soft-reset hold counter (holds reset for 4 cycles)
    logic [2:0]  soft_reset_cnt;

    // =======================================================================
    //  AXI4-Lite Write FSM
    // =======================================================================
    //  We accept AW and W simultaneously (both ready asserted together).
    //  When both handshakes complete, we perform the register write and
    //  present the B response.
    // =======================================================================
    logic        aw_latched;
    logic [31:0] aw_addr_r;
    logic        w_latched;
    logic [31:0] w_data_r;
    logic [3:0]  w_strb_r;

    // AW ready: accept when we have no pending write and B channel is clear
    assign s_axil_awready = !aw_latched && !s_axil_bvalid;
    // W ready: accept when we have no pending write data and B channel is clear
    assign s_axil_wready  = !w_latched  && !s_axil_bvalid;

    // Write response is always OKAY (no decode errors for valid addresses)
    assign s_axil_bresp = AXI_RESP_OKAY;

    // Latch AW and W channels; perform write when both are captured
    logic wr_en;
    logic [31:0] wr_addr;
    logic [31:0] wr_data;
    logic [3:0]  wr_strb;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_latched <= 1'b0;
            aw_addr_r  <= 32'd0;
            w_latched  <= 1'b0;
            w_data_r   <= 32'd0;
            w_strb_r   <= 4'd0;
        end else begin
            // wr_en clearing has priority over new latch-set to prevent
            // latches getting stuck when AW+W arrive simultaneously
            if (wr_en) begin
                aw_latched <= 1'b0;
                w_latched  <= 1'b0;
            end else begin
                if (s_axil_awvalid && s_axil_awready)
                    aw_latched <= 1'b1;
                if (s_axil_wvalid && s_axil_wready)
                    w_latched <= 1'b1;
            end

            if (s_axil_awvalid && s_axil_awready)
                aw_addr_r <= s_axil_awaddr;

            if (s_axil_wvalid && s_axil_wready) begin
                w_data_r <= s_axil_wdata;
                w_strb_r <= s_axil_wstrb;
            end
        end
    end

    // Determine when both AW and W data are available (possibly in same cycle)
    logic aw_fire, w_fire;
    assign aw_fire = (s_axil_awvalid && s_axil_awready) || aw_latched;
    assign w_fire  = (s_axil_wvalid  && s_axil_wready)  || w_latched;
    assign wr_en   = aw_fire && w_fire && !s_axil_bvalid;

    // Select between newly arriving data and latched data
    assign wr_addr = aw_latched ? aw_addr_r : s_axil_awaddr;
    assign wr_data = w_latched  ? w_data_r  : s_axil_wdata;
    assign wr_strb = w_latched  ? w_strb_r  : s_axil_wstrb;

    // BVALID management
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            s_axil_bvalid <= 1'b0;
        else if (wr_en)
            s_axil_bvalid <= 1'b1;
        else if (s_axil_bvalid && s_axil_bready)
            s_axil_bvalid <= 1'b0;
    end

    // =======================================================================
    //  Byte-lane write helper: apply strobes to produce new register value
    // =======================================================================
    function automatic logic [31:0] strb_write(
        input logic [31:0] old_val,
        input logic [31:0] new_val,
        input logic [3:0]  strb
    );
        logic [31:0] result;
        result[ 7: 0] = strb[0] ? new_val[ 7: 0] : old_val[ 7: 0];
        result[15: 8] = strb[1] ? new_val[15: 8] : old_val[15: 8];
        result[23:16] = strb[2] ? new_val[23:16] : old_val[23:16];
        result[31:24] = strb[3] ? new_val[31:24] : old_val[31:24];
        return result;
    endfunction

    // Only the low 10 bits of GEMM SADDR and the low 8 bits of SDATA are kept
    assign gemm_saddr_w = strb_write(reg_gemm_saddr, wr_data, wr_strb);
    assign gemm_sdata_w = strb_write(reg_gemm_sdata, wr_data, wr_strb);

    // =======================================================================
    //  Register write logic
    // =======================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_ctrl           <= 32'd0;
            reg_ucode_base     <= 32'd0;
            reg_ucode_len      <= 32'd0;
            reg_ddr_base_act   <= 32'd0;
            reg_ddr_base_wgt   <= 32'd0;
            reg_ddr_base_kv    <= 32'd0;
            reg_ddr_base_out   <= 32'd0;
            reg_model_hidden   <= 32'd0;
            reg_model_heads    <= 32'd0;
            reg_model_head_dim <= 32'd0;
            reg_seq_len        <= 32'd0;
            reg_token_idx      <= 32'd0;
            reg_debug_ctrl     <= 32'd0;
            reg_exec_mode      <= 32'd0;
            reg_prog_addr     <= 32'd0;
            reg_prog_len      <= 32'd0;
            reg_td_addr       <= 32'd0;
            reg_td_len        <= 32'd0;
            reg_ucode_wdata0   <= 32'd0;
            reg_ucode_wdata1   <= 32'd0;
            reg_ucode_wdata2   <= 32'd0;
            reg_ucode_wdata3   <= 32'd0;
            reg_ucode_waddr    <= 32'd0;
            uc_wr_en_r         <= 1'b0;
            reg_gemm_saddr     <= 32'd0;
            reg_gemm_sdata     <= 32'd0;
            gemm_swr_r         <= 1'b0;
            gemm_srd_r         <= 1'b0;
            gemm_sinc_r        <= 1'b0;
            soft_reset_cnt     <= 3'd0;
        end else begin
            // ----------------------------------------------------------
            //  START bit auto-clear: pulse for exactly 1 cycle
            // ----------------------------------------------------------
            if (reg_ctrl[CTRL_START])
                reg_ctrl[CTRL_START] <= 1'b0;

            // ----------------------------------------------------------
            //  SOFT_RESET auto-clear after 4 cycles
            // ----------------------------------------------------------
            if (reg_ctrl[CTRL_SOFT_RESET]) begin
                if (soft_reset_cnt == 3'd3) begin
                    reg_ctrl[CTRL_SOFT_RESET] <= 1'b0;
                    soft_reset_cnt            <= 3'd0;
                end else begin
                    soft_reset_cnt <= soft_reset_cnt + 3'd1;
                end
            end

            // ----------------------------------------------------------
            //  Register write decode
            // ----------------------------------------------------------
            // ucode write strobe is a single-cycle pulse; default low
            uc_wr_en_r <= 1'b0;
            // GEMM SRAM access strobes are single-cycle pulses; default low
            gemm_swr_r <= 1'b0;
            gemm_srd_r <= 1'b0;
            gemm_sinc_r <= 1'b0;
            // A pending auto-increment lands one cycle after the access pulse,
            // so the address presented during the pulse is the pre-increment
            // value.  An explicit SADDR write in the same cycle wins.
            if (gemm_sinc_d)
                reg_gemm_saddr <= {16'd0, reg_gemm_saddr[15:0] + 16'd1};
            if (wr_en) begin
                case (wr_addr[7:0])   // decode lower 8 bits of address
                    REG_CTRL[7:0]: begin
                        reg_ctrl <= strb_write(reg_ctrl, wr_data, wr_strb);
                        // Reset the soft-reset counter whenever CTRL is written
                        if (wr_strb[0] && wr_data[CTRL_SOFT_RESET])
                            soft_reset_cnt <= 3'd0;
                    end
                    // REG_STATUS is read-only -- writes are silently ignored
                    REG_UCODE_BASE[7:0]:     reg_ucode_base     <= strb_write(reg_ucode_base,     wr_data, wr_strb);
                    REG_UCODE_LEN[7:0]:      reg_ucode_len      <= strb_write(reg_ucode_len,      wr_data, wr_strb);
                    REG_DDR_BASE_ACT[7:0]:   reg_ddr_base_act   <= strb_write(reg_ddr_base_act,   wr_data, wr_strb);
                    REG_DDR_BASE_WGT[7:0]:   reg_ddr_base_wgt   <= strb_write(reg_ddr_base_wgt,   wr_data, wr_strb);
                    REG_DDR_BASE_KV[7:0]:    reg_ddr_base_kv    <= strb_write(reg_ddr_base_kv,    wr_data, wr_strb);
                    REG_DDR_BASE_OUT[7:0]:   reg_ddr_base_out   <= strb_write(reg_ddr_base_out,   wr_data, wr_strb);
                    REG_MODEL_HIDDEN[7:0]:   reg_model_hidden   <= strb_write(reg_model_hidden,   wr_data, wr_strb);
                    REG_MODEL_HEADS[7:0]:    reg_model_heads     <= strb_write(reg_model_heads,    wr_data, wr_strb);
                    REG_MODEL_HEAD_DIM[7:0]: reg_model_head_dim <= strb_write(reg_model_head_dim, wr_data, wr_strb);
                    REG_SEQ_LEN[7:0]:        reg_seq_len        <= strb_write(reg_seq_len,        wr_data, wr_strb);
                    REG_TOKEN_IDX[7:0]:      reg_token_idx      <= strb_write(reg_token_idx,      wr_data, wr_strb);
                    REG_DEBUG_CTRL[7:0]:     reg_debug_ctrl     <= strb_write(reg_debug_ctrl,     wr_data, wr_strb);
                    REG_EXEC_MODE[7:0]:      reg_exec_mode      <= strb_write(reg_exec_mode,      wr_data, wr_strb);
                    REG_PROG_ADDR[7:0]:      reg_prog_addr     <= strb_write(reg_prog_addr,     wr_data, wr_strb);
                    REG_PROG_LEN[7:0]:       reg_prog_len      <= strb_write(reg_prog_len,      wr_data, wr_strb);
                    REG_TD_ADDR[7:0]:        reg_td_addr       <= strb_write(reg_td_addr,       wr_data, wr_strb);
                    REG_TD_LEN[7:0]:         reg_td_len        <= strb_write(reg_td_len,        wr_data, wr_strb);
                    REG_UCODE_WDATA0[7:0]:   reg_ucode_wdata0   <= strb_write(reg_ucode_wdata0,   wr_data, wr_strb);
                    REG_UCODE_WDATA1[7:0]:   reg_ucode_wdata1   <= strb_write(reg_ucode_wdata1,   wr_data, wr_strb);
                    REG_UCODE_WDATA2[7:0]:   reg_ucode_wdata2   <= strb_write(reg_ucode_wdata2,   wr_data, wr_strb);
                    REG_UCODE_WDATA3[7:0]:   reg_ucode_wdata3   <= strb_write(reg_ucode_wdata3,   wr_data, wr_strb);
                    REG_UCODE_WADDR[7:0]:    reg_ucode_waddr    <= strb_write(reg_ucode_waddr,    wr_data, wr_strb);
                    REG_UCODE_WCMD[7:0]: begin
                        if (wr_strb[0] && wr_data[0])
                            uc_wr_en_r <= 1'b1;
                    end
                    REG_GEMM_SADDR[7:0]:    reg_gemm_saddr <= {16'd0, gemm_saddr_w[15:0]};
                    REG_GEMM_SDATA[7:0]:    reg_gemm_sdata <= {24'd0, gemm_sdata_w[7:0]};
                    REG_GEMM_SRDATA[7:0]:   ;   // read-only
                    REG_GEMM_SCTRL[7:0]: begin
                        // bit0: SRAM write, bit1: SRAM read (skipped when bit0 is set),
                        // bit2: SADDR increments by one after this access.
                        if (wr_strb[0]) begin
                            gemm_swr_r <= wr_data[GEMM_SCTRL_WR];
                            gemm_srd_r <= wr_data[GEMM_SCTRL_RD] && !wr_data[GEMM_SCTRL_WR];
                            gemm_sinc_r <= (wr_data[GEMM_SCTRL_WR] || wr_data[GEMM_SCTRL_RD]) &&
                                           wr_data[GEMM_SCTRL_INC];
                        end
                    end
                    // REG_GRAPH_STATUS, REG_GRAPH_PC, REG_GRAPH_LAST_OP are read-only
                    default: ;  // unmapped -- silently ignore
                endcase
            end
        end
    end

    // =======================================================================
    //  AXI4-Lite Read FSM
    // =======================================================================
    //  Accept AR, decode address, drive R data.
    // =======================================================================
    logic        rd_pending;
    logic [31:0] rd_addr_r;

    assign s_axil_arready = !rd_pending && !s_axil_rvalid;
    assign s_axil_rresp   = AXI_RESP_OKAY;

    // Assemble the read-only STATUS register from external inputs
    logic [31:0] status_reg;
    assign status_reg = {29'd0, error_i, busy_i, done_i};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axil_rvalid <= 1'b0;
            s_axil_rdata  <= 32'd0;
            rd_pending    <= 1'b0;
            rd_addr_r     <= 32'd0;
        end else begin
            // Latch read address
            if (s_axil_arvalid && s_axil_arready) begin
                rd_pending <= 1'b1;
                rd_addr_r  <= s_axil_araddr;
            end

            // Drive read data one cycle after accepting AR
            if (rd_pending && !s_axil_rvalid) begin
                s_axil_rvalid <= 1'b1;
                rd_pending    <= 1'b0;

                case (rd_addr_r[7:0])
                    REG_CTRL[7:0]:           s_axil_rdata <= reg_ctrl;
                    REG_STATUS[7:0]:         s_axil_rdata <= status_reg;
                    REG_UCODE_BASE[7:0]:     s_axil_rdata <= reg_ucode_base;
                    REG_UCODE_LEN[7:0]:      s_axil_rdata <= reg_ucode_len;
                    REG_DDR_BASE_ACT[7:0]:   s_axil_rdata <= reg_ddr_base_act;
                    REG_DDR_BASE_WGT[7:0]:   s_axil_rdata <= reg_ddr_base_wgt;
                    REG_DDR_BASE_KV[7:0]:    s_axil_rdata <= reg_ddr_base_kv;
                    REG_DDR_BASE_OUT[7:0]:   s_axil_rdata <= reg_ddr_base_out;
                    REG_MODEL_HIDDEN[7:0]:   s_axil_rdata <= reg_model_hidden;
                    REG_MODEL_HEADS[7:0]:    s_axil_rdata <= reg_model_heads;
                    REG_MODEL_HEAD_DIM[7:0]: s_axil_rdata <= reg_model_head_dim;
                    REG_SEQ_LEN[7:0]:        s_axil_rdata <= reg_seq_len;
                    REG_TOKEN_IDX[7:0]:      s_axil_rdata <= reg_token_idx;
                    REG_DEBUG_CTRL[7:0]:     s_axil_rdata <= reg_debug_ctrl;
                    REG_EXEC_MODE[7:0]:      s_axil_rdata <= reg_exec_mode;
                    REG_PROG_ADDR[7:0]:      s_axil_rdata <= reg_prog_addr;
                    REG_PROG_LEN[7:0]:       s_axil_rdata <= reg_prog_len;
                    REG_TD_ADDR[7:0]:        s_axil_rdata <= reg_td_addr;
                    REG_TD_LEN[7:0]:         s_axil_rdata <= reg_td_len;
                    // performance counters are read-only (writes ignored)
                    REG_PERF_TOTAL[7:0]:      s_axil_rdata <= perf_total_i;
                    REG_PERF_GEMM[7:0]:       s_axil_rdata <= perf_gemm_i;
                    REG_PERF_SOFTMAX[7:0]:    s_axil_rdata <= perf_softmax_i;
                    REG_PERF_DMA[7:0]:        s_axil_rdata <= perf_dma_i;
                    REG_PERF_REDUCE[7:0]:     s_axil_rdata <= perf_reduce_i;
                    REG_PERF_MATH[7:0]:       s_axil_rdata <= perf_math_i;
                    REG_PERF_GATHER[7:0]:     s_axil_rdata <= perf_gather_i;
                    REG_PERF_SLICE[7:0]:      s_axil_rdata <= perf_slice_i;
                    REG_PERF_CONCAT[7:0]:     s_axil_rdata <= perf_concat_i;
                    REG_PERF_AVGPOOL[7:0]:    s_axil_rdata <= perf_avgpool_i;
                    REG_PERF_EW[7:0]:         s_axil_rdata <= perf_ew_i;
                    REG_PERF_OVERLAP[7:0]:    s_axil_rdata <= perf_overlap_i;
                    REG_PERF_STALL[7:0]:      s_axil_rdata <= perf_stall_i;
                    REG_UCODE_WDATA0[7:0]:   s_axil_rdata <= reg_ucode_wdata0;
                    REG_UCODE_WDATA1[7:0]:   s_axil_rdata <= reg_ucode_wdata1;
                    REG_UCODE_WDATA2[7:0]:   s_axil_rdata <= reg_ucode_wdata2;
                    REG_UCODE_WDATA3[7:0]:   s_axil_rdata <= reg_ucode_wdata3;
                    REG_UCODE_WADDR[7:0]:    s_axil_rdata <= reg_ucode_waddr;
                    REG_UCODE_WCMD[7:0]:     s_axil_rdata <= 32'd0;
                    REG_GEMM_SADDR[7:0]:     s_axil_rdata <= reg_gemm_saddr;
                    REG_GEMM_SDATA[7:0]:     s_axil_rdata <= reg_gemm_sdata;
                    REG_GEMM_SRDATA[7:0]:    s_axil_rdata <= {24'd0, reg_gemm_srdata};
                    REG_GEMM_SCTRL[7:0]:     s_axil_rdata <= 32'd0;   // trigger-only, reads as 0
                    REG_GRAPH_STATUS[7:0]:   s_axil_rdata <= graph_status_i;
                    REG_GRAPH_PC[7:0]:       s_axil_rdata <= graph_pc_i;
                    REG_GRAPH_LAST_OP[7:0]:  s_axil_rdata <= graph_last_op_i;
                    default:                 s_axil_rdata <= 32'hDEAD_BEEF;
                endcase
            end

            // De-assert RVALID when master accepts the data
            if (s_axil_rvalid && s_axil_rready)
                s_axil_rvalid <= 1'b0;
        end
    end

    // =======================================================================
    //  GEMM SRAM read-data capture
    //  The SRAM registers the address on the cycle gemm_srd_o is high, so the
    //  data is valid on the following cycle (1-cycle read latency).
    // =======================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            gemm_srd_d     <= 1'b0;
            gemm_srd_ok_d  <= 1'b0;
            gemm_sinc_d    <= 1'b0;
            reg_gemm_srdata <= 8'd0;
        end else begin
            gemm_srd_d    <= gemm_srd_r;
            gemm_srd_ok_d <= gemm_srd_ok_i;
            gemm_sinc_d   <= gemm_sinc_r;
            // Only capture reads that were accepted by the SRAM arbiter
            if (gemm_srd_d && gemm_srd_ok_d)
                reg_gemm_srdata <= {24'd0, gemm_srdata_i};
        end
    end

    // =======================================================================
    //  Output assignments
    // =======================================================================
    assign ctrl_o           = reg_ctrl;
    assign status_o         = status_reg;
    assign ucode_base_o     = reg_ucode_base;
    assign ucode_len_o      = reg_ucode_len;
    assign ddr_base_act_o   = reg_ddr_base_act;
    assign ddr_base_wgt_o   = reg_ddr_base_wgt;
    assign ddr_base_kv_o    = reg_ddr_base_kv;
    assign ddr_base_out_o   = reg_ddr_base_out;
    assign model_hidden_o   = reg_model_hidden;
    assign model_heads_o    = reg_model_heads;
    assign model_head_dim_o = reg_model_head_dim;
    assign seq_len_o        = reg_seq_len;
    assign token_idx_o      = reg_token_idx;
    assign debug_ctrl_o     = reg_debug_ctrl;
    assign exec_mode_o      = reg_exec_mode;
    assign prog_addr_o      = reg_prog_addr;
    assign prog_len_o       = reg_prog_len;
    assign td_addr_o        = reg_td_addr;
    assign td_len_o         = reg_td_len;

    // Microcode load port
    assign uc_wr_en_o   = uc_wr_en_r;
    assign uc_wr_addr_o = reg_ucode_waddr[9:0];
    assign uc_wr_data_o = {reg_ucode_wdata3, reg_ucode_wdata2,
                           reg_ucode_wdata1, reg_ucode_wdata0};

    // GEMM debug SRAM port
    assign gemm_saddr_o  = reg_gemm_saddr[15:0];
    assign gemm_sdata_o  = reg_gemm_sdata[7:0];
    assign gemm_swr_o    = gemm_swr_r;
    assign gemm_srd_o    = gemm_srd_r;

    // START is a single-cycle pulse derived from the register bit
    assign start_pulse_o = reg_ctrl[CTRL_START];

    // SOFT_RESET stays high while the counter is active
    assign soft_reset_o  = reg_ctrl[CTRL_SOFT_RESET];

endmodule : axi_lite_regs
