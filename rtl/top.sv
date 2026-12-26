// =============================================================================
// NPU Top-Level Module
// Transformer Inference Accelerator (INT8)
// Synthesizable SystemVerilog - Xilinx FPGA Target
// =============================================================================
`default_nettype none

module top
    import npu_pkg::*;
    import isa_pkg::*;
    import axi_types_pkg::*;
#(
    parameter int ARRAY_M       = 16,
    parameter int ARRAY_N       = 16,
    parameter int P_DATA_W      = 8,
    parameter int P_ACC_W       = 32,
    parameter int P_AXI_DATA_W  = 128,
    parameter int P_AXI_ADDR_W  = 32,
    parameter int P_AXI_STRB_W  = P_AXI_DATA_W / 8,
    parameter int P_AXI_ID_W    = 4,
    parameter int P_SRAM_ADDR_W = 16,
    parameter int P_UCODE_DEPTH = 1024
)(
    input  wire                         clk,
    input  wire                         rst_n,

    // ---- AXI4-Lite Slave (Control Plane) ----
    input  wire  [31:0]                 s_axil_awaddr,
    input  wire                         s_axil_awvalid,
    output wire                         s_axil_awready,
    input  wire  [31:0]                 s_axil_wdata,
    input  wire  [3:0]                  s_axil_wstrb,
    input  wire                         s_axil_wvalid,
    output wire                         s_axil_wready,
    output wire  [1:0]                  s_axil_bresp,
    output wire                         s_axil_bvalid,
    input  wire                         s_axil_bready,
    input  wire  [31:0]                 s_axil_araddr,
    input  wire                         s_axil_arvalid,
    output wire                         s_axil_arready,
    output wire  [31:0]                 s_axil_rdata,
    output wire  [1:0]                  s_axil_rresp,
    output wire                         s_axil_rvalid,
    input  wire                         s_axil_rready,

    // ---- AXI4 Master (Data Plane - DMA) ----
    output wire  [P_AXI_ID_W-1:0]      m_axi_arid,
    output wire  [P_AXI_ADDR_W-1:0]    m_axi_araddr,
    output wire  [7:0]                  m_axi_arlen,
    output wire  [2:0]                  m_axi_arsize,
    output wire  [1:0]                  m_axi_arburst,
    output wire                         m_axi_arvalid,
    input  wire                         m_axi_arready,
    input  wire  [P_AXI_ID_W-1:0]      m_axi_rid,
    input  wire  [P_AXI_DATA_W-1:0]    m_axi_rdata,
    input  wire  [1:0]                  m_axi_rresp,
    input  wire                         m_axi_rlast,
    input  wire                         m_axi_rvalid,
    output wire                         m_axi_rready,
    output wire  [P_AXI_ID_W-1:0]      m_axi_awid,
    output wire  [P_AXI_ADDR_W-1:0]    m_axi_awaddr,
    output wire  [7:0]                  m_axi_awlen,
    output wire  [2:0]                  m_axi_awsize,
    output wire  [1:0]                  m_axi_awburst,
    output wire                         m_axi_awvalid,
    input  wire                         m_axi_awready,
    output wire  [P_AXI_DATA_W-1:0]    m_axi_wdata,
    output wire  [P_AXI_STRB_W-1:0]    m_axi_wstrb,
    output wire                         m_axi_wlast,
    output wire                         m_axi_wvalid,
    input  wire                         m_axi_wready,
    input  wire  [P_AXI_ID_W-1:0]      m_axi_bid,
    input  wire  [1:0]                  m_axi_bresp,
    input  wire                         m_axi_bvalid,
    output wire                         m_axi_bready
);

    // =========================================================================
    // Internal signals
    // =========================================================================
    // Control registers
    wire        start_pulse;
    wire        soft_reset;
    wire [31:0] reg_ctrl;
    wire [31:0] reg_status;
    wire [31:0] reg_ucode_base;
    wire [31:0] reg_ucode_len;
    wire [31:0] reg_ddr_base_act;
    wire [31:0] reg_ddr_base_wgt;
    wire [31:0] reg_ddr_base_kv;
    wire [31:0] reg_ddr_base_out;
    wire [31:0] reg_model_hidden;
    wire [31:0] reg_model_heads;
    wire [31:0] reg_model_head_dim;
    wire [31:0] reg_seq_len;
    wire [31:0] reg_token_idx;
    wire [31:0] reg_debug_ctrl;
    wire [31:0] reg_exec_mode;
    wire        uc_wr_en;
    wire [9:0]  uc_wr_addr;
    wire [127:0] uc_wr_data;
    // GEMM debug SRAM port (TNP-004a): host access to the 1 KB GEMM byte SRAM
    wire        [15:0] gemm_saddr;      // byte address in the 64 KB data SRAM
    wire        [7:0] gemm_sdata;
    wire              gemm_swr;      // 1-cycle pulse: write SDATA at SADDR
    wire              gemm_srd;      // 1-cycle pulse: read SADDR
    wire        [7:0] gemm_srdata;   // read data, captured by u_regs one cycle after gemm_srd

    // Graph mode status (graph_top outputs; all zero in legacy mode)
    logic [31:0] graph_status_w;
    logic [31:0] graph_pc_w;
    logic [31:0] graph_last_op_w;
    logic        graph_busy;
    logic        graph_done;
    // Graph-mode DMA / GEMM command ports of graph_top
    logic        gp_dma_cmd_valid;
    logic [31:0] gp_dma_ddr_addr;
    logic [15:0] gp_dma_sram_addr, gp_dma_length;
    logic        gp_dma_direction, gp_dma_strided;
    logic [31:0] gp_dma_stride;
    logic [15:0] gp_dma_count, gp_dma_block_len;
    logic        gp_gm_cmd_valid;
    logic [15:0] gp_gm_src0, gp_gm_src1, gp_gm_dst, gp_gm_m, gp_gm_n, gp_gm_k, gp_gm_imm;
    logic [7:0]  gp_gm_flags, gp_gm_dtype;
    // Graph mode performance counters (cycle counts, see graph_dispatch)
    logic [31:0] perf_total, perf_gemm, perf_softmax, perf_dma, perf_reduce, perf_math;
    logic [31:0] perf_gather, perf_slice, perf_concat, perf_avgpool, perf_ew, perf_overlap, perf_stall;
    // Graph loader image location (HBM byte address / byte length)
    logic [31:0] reg_prog_addr, reg_prog_len, reg_td_addr, reg_td_len;

    // Exec mode convenience
    wire graph_mode = (reg_exec_mode[0] == 1'b1);

    logic npu_done;
    logic npu_busy;
    logic npu_error;

    wire rst_int_n;
    assign rst_int_n = rst_n & ~soft_reset;

    // Scoreboard
    logic                        issue_valid;
    logic [2:0]                  issue_engine_id;
    logic [NUM_ENGINES-1:0]      engine_busy;
    logic [NUM_ENGINES-1:0]      can_issue;
    logic [7:0]                  can_issue_8;  // NUM_ENGINES = 8: no padding needed
    logic [NUM_ENGINES-1:0]      engine_done_vec;
    logic                        all_idle;

    // Barrier
    logic barrier_trigger;
    logic barrier_stall;

    // Fetch -> Decode
    logic              fetch_instr_valid;
    logic              fetch_instr_ready;
    logic [127:0]      fetch_instr_data;
    logic [P_SRAM_ADDR_W-1:0] fetch_pc;
    logic              fetch_done;

    // UCODE SRAM
    logic                       uc_rd_en;
    logic [P_SRAM_ADDR_W-1:0]  uc_rd_addr;
    logic [127:0]               uc_rd_data;
    logic                       uc_rd_valid;

    // Engine command signals from decode
    logic       gemm_cmd_valid, softmax_cmd_valid, layernorm_cmd_valid;
    logic       gelu_cmd_valid, vec_cmd_valid, dma_rd_cmd_valid, dma_wr_cmd_valid;
    logic       kv_cmd_valid;

    // Engine status
    logic gemm_done, softmax_done, layernorm_done, gelu_done, vec_done, rmsnorm_done, rope_done;
    // legacy engine commands from ucode_decode (TNP-016 phase 1)
    logic [15:0] softmax_cmd_src0, softmax_cmd_dst, softmax_cmd_len;
    logic [7:0]  softmax_cmd_flags;
    logic [15:0] layernorm_cmd_src0, layernorm_cmd_dst, layernorm_cmd_len;
    logic [7:0]  layernorm_cmd_flags;
    logic [15:0] gelu_cmd_src0, gelu_cmd_dst, gelu_cmd_len;
    logic [7:0]  gelu_cmd_flags;
    logic [15:0] vec_cmd_src0, vec_cmd_src1, vec_cmd_dst, vec_cmd_len, vec_cmd_imm;
    logic [7:0]  vec_cmd_flags;
    logic        silu_mode;
    // legacy engine ports / status
    logic        ln_busy, ln_done, ln_rd0_en, ln_rd1_en, ln_wr_en;
    logic [15:0] ln_rd0_addr, ln_rd1_addr, ln_wr_addr;
    logic [7:0]  ln_wr_data;
    logic        ge_busy, ge_done, ge_rd_en, ge_wr_en;
    logic [15:0] ge_rd_addr, ge_wr_addr;
    logic [7:0]  ge_wr_data;
    logic        ve_busy, ve_done, ve_rd0_en, ve_rd1_en, ve_wr_en;
    logic [15:0] ve_rd0_addr, ve_rd1_addr, ve_wr_addr;
    logic [7:0]  ve_wr_data;
    logic [7:0]  ln_rd1_data, ve_rd1_data;
    // KV cache (TNP-018 phase 2b): commands are issued to the DMA engine slot
    logic [7:0]  kv_cmd_opcode, kv_cmd_flags;
    logic [15:0] kv_cmd_src0, kv_cmd_dst, kv_cmd_len, kv_cmd_imm;
    logic        kv_busy, kv_done, kv_rd_en, kv_wr_en;
    logic [15:0] kv_rd_addr, kv_wr_addr;
    logic [7:0]  kv_wr_data;
    logic        kv_append_valid, kv_append_ready, kv_append_done, kv_append_is_v;
    logic [1:0]  kv_append_layer, kv_append_head;
    logic [8:0]  kv_append_time;
    logic [127:0] kv_append_data;
    logic        kv_read_req_valid, kv_read_req_ready, kv_read_is_v;
    logic [1:0]  kv_read_layer, kv_read_head;
    logic [8:0]  kv_read_time_start, kv_read_time_len;
    logic        kv_read_data_valid, kv_read_data_last;
    logic [127:0] kv_read_data;
    // phase 2a: rmsnorm / rope (LLaMA block)
    logic        rmsnorm_cmd_valid, rope_cmd_valid;
    logic [15:0] rmsnorm_cmd_src0, rmsnorm_cmd_dst, rmsnorm_cmd_len, rmsnorm_cmd_gamma;
    logic [15:0] rope_cmd_src0, rope_cmd_dst, rope_cmd_num_rows, rope_cmd_head_dim, rope_cmd_pos_offset, rope_cmd_sin_base, rope_cmd_cos_base;
    logic        rn_busy, rn_done, rn_rd0_en, rn_rd1_en, rn_wr_en;
    logic [15:0] rn_rd0_addr, rn_rd1_addr, rn_wr_addr;
    logic [7:0]  rn_wr_data, rn_rd1_data;
    logic        rp_busy, rp_done, rp_rd0_en, rp_rd1_en, rp_wr_en;
    logic [15:0] rp_rd0_addr, rp_rd1_addr, rp_wr_addr;
    logic [7:0]  rp_wr_data, rp_rd1_data;
    logic        dma_cp_done;          // SRAM0 -> SRAM1 copy finished (legacy DMA done)
    logic        dma_ld_to_sram1;     // current legacy load writes SRAM1 (flags[7])
    logic        dma_cp_rd_en_q;       // copy FSM: registered SRAM0 read (on the SRAM in CP_DATA)
    logic [15:0] dma_cp_rd_addr_q;
    logic        dma_cp_wr_en;        // copy FSM: SRAM1 write request (CP_DATA)
    logic [15:0] dma_cp_addr;
    logic        dma_cp_active;
    logic dma_rd_done, dma_wr_done;
    logic dma_rd_busy, dma_wr_busy;

    // DMA command
    logic        dma_rd_int_cmd_valid, dma_rd_int_cmd_ready;
    logic [31:0] dma_rd_int_cmd_addr;
    logic [23:0] dma_rd_int_cmd_len;
    logic [3:0]  dma_rd_int_cmd_tag;
    logic        dma_rd_data_valid, dma_rd_data_ready;
    logic [P_AXI_DATA_W-1:0] dma_rd_data;
    logic        dma_rd_data_last;

    logic        dma_wr_int_cmd_valid, dma_wr_int_cmd_ready;
    logic [31:0] dma_wr_int_cmd_addr;
    logic [23:0] dma_wr_int_cmd_len;
    logic [3:0]  dma_wr_int_cmd_tag;
    // DMA write engine data input (SRAM -> AXI deserializer, see the bridge below)
    logic                    dma_wr_data_ready;
    logic                    dma_st_data_valid, dma_st_last_beat;
    logic [P_AXI_DATA_W-1:0] dma_st_beat;
    wire  [7:0]              gemm_sram_dout;
    logic                    gm_busy;        // GEMM engine busy (declared here for dbg_ok)
    wire                     dbg_ok;         // debug port may access the GEMM SRAM
    wire                     gl_busy;         // graph loader active (declared here for npu_busy)
    logic                    graph_gm_dtype_err;  // a graph GEMM asked for a non-INT8 dtype

    // Decoded fields from decoder
    logic [15:0] dec_gemm_src0, dec_gemm_src1, dec_gemm_dst;
    logic [15:0] dec_gemm_m, dec_gemm_n, dec_gemm_k;
    logic [7:0]  dec_gemm_flags;
    logic [15:0] dec_dma_rd_src, dec_dma_rd_dst, dec_dma_rd_len;
    logic [7:0]  dec_dma_rd_flags;
    logic [15:0] dec_dma_wr_src, dec_dma_wr_dst, dec_dma_wr_len;
    logic [7:0]  dec_dma_wr_flags;
    ucode_instr_t decoded_instr;
    logic program_end;

    // Compose engine_done vector
    assign engine_done_vec[0] = gemm_done;
    assign engine_done_vec[1] = softmax_done;
    assign engine_done_vec[2] = layernorm_done;
    assign engine_done_vec[3] = gelu_done;
    assign engine_done_vec[4] = vec_done;
    assign engine_done_vec[5] = dma_rd_done | dma_wr_done | dma_cp_done | kv_done;   // KV shares the DMA engine slot
    assign engine_done_vec[6] = rmsnorm_done;
    assign engine_done_vec[7] = rope_done;

    // In graph mode, legacy pipeline is idle; graph_top drives done/busy/error
    // In legacy mode, legacy pipeline is active
    wire legacy_start_pulse = start_pulse && !graph_mode;

    // Graph mode: busy from the loader (program/TD image) and graph_top;
    // error from the dispatcher error flag or an unsupported strided DMA.
    logic graph_dma_err;
    assign npu_busy  = graph_mode ? (gl_busy | graph_busy) : |engine_busy;
    assign npu_error = graph_mode ? (graph_status_w[2] | graph_dma_err | graph_gm_dtype_err) : 1'b0;   // [2] = dispatcher error

    // Latch done signal so it persists until next START
    logic npu_done_latch;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n)
            npu_done_latch <= 1'b0;
        else if (legacy_start_pulse)
            npu_done_latch <= 1'b0;
        else if (!graph_mode && (program_end || fetch_done))
            npu_done_latch <= 1'b1;
        else if (graph_mode && graph_done)
            npu_done_latch <= 1'b1;
    end
    assign npu_done = npu_done_latch;

    // =========================================================================
    // AXI4-Lite Register Bank
    // =========================================================================
    axi_lite_regs u_regs (
        .clk              (clk),
        .rst_n            (rst_n),
        .s_axil_awaddr    (s_axil_awaddr),
        .s_axil_awvalid   (s_axil_awvalid),
        .s_axil_awready   (s_axil_awready),
        .s_axil_wdata     (s_axil_wdata),
        .s_axil_wstrb     (s_axil_wstrb),
        .s_axil_wvalid    (s_axil_wvalid),
        .s_axil_wready    (s_axil_wready),
        .s_axil_bresp     (s_axil_bresp),
        .s_axil_bvalid    (s_axil_bvalid),
        .s_axil_bready    (s_axil_bready),
        .s_axil_araddr    (s_axil_araddr),
        .s_axil_arvalid   (s_axil_arvalid),
        .s_axil_arready   (s_axil_arready),
        .s_axil_rdata     (s_axil_rdata),
        .s_axil_rresp     (s_axil_rresp),
        .s_axil_rvalid    (s_axil_rvalid),
        .s_axil_rready    (s_axil_rready),
        .done_i           (npu_done),
        .busy_i           (npu_busy),
        .error_i          (npu_error),
        .ctrl_o           (reg_ctrl),
        .status_o         (reg_status),
        .ucode_base_o     (reg_ucode_base),
        .ucode_len_o      (reg_ucode_len),
        .ddr_base_act_o   (reg_ddr_base_act),
        .ddr_base_wgt_o   (reg_ddr_base_wgt),
        .ddr_base_kv_o    (reg_ddr_base_kv),
        .ddr_base_out_o   (reg_ddr_base_out),
        .model_hidden_o   (reg_model_hidden),
        .model_heads_o    (reg_model_heads),
        .model_head_dim_o (reg_model_head_dim),
        .seq_len_o        (reg_seq_len),
        .token_idx_o      (reg_token_idx),
        .debug_ctrl_o     (reg_debug_ctrl),
        .exec_mode_o      (reg_exec_mode),
        .prog_addr_o      (reg_prog_addr),
        .prog_len_o       (reg_prog_len),
        .td_addr_o        (reg_td_addr),
        .td_len_o         (reg_td_len),
        .perf_total_i     (perf_total),
        .perf_gemm_i      (perf_gemm),
        .perf_softmax_i   (perf_softmax),
        .perf_dma_i       (perf_dma),
        .perf_reduce_i    (perf_reduce),
        .perf_math_i      (perf_math),
        .perf_gather_i    (perf_gather),
        .perf_slice_i     (perf_slice),
        .perf_concat_i    (perf_concat),
        .perf_avgpool_i   (perf_avgpool),
        .perf_ew_i        (perf_ew),
        .perf_overlap_i   (perf_overlap),
        .perf_stall_i     (perf_stall),
        .uc_wr_en_o       (uc_wr_en),
        .uc_wr_addr_o     (uc_wr_addr),
        .uc_wr_data_o     (uc_wr_data),
        .gemm_saddr_o     (gemm_saddr),
        .gemm_sdata_o     (gemm_sdata),
        .gemm_srdata_i    (gemm_srdata),
        .gemm_swr_o       (gemm_swr),
        .gemm_srd_o       (gemm_srd),
        .gemm_srd_ok_i    (dbg_ok),
        .graph_status_i   (graph_status_w),
        .graph_pc_i       (graph_pc_w),
        .graph_last_op_i  (graph_last_op_w),
        .start_pulse_o    (start_pulse),
        .soft_reset_o     (soft_reset)
    );

    // =========================================================================
    // AXI4 DMA Read Master
    // =========================================================================
    axi_dma_rd #(
        .AXI_DATA_W    (P_AXI_DATA_W),
        .AXI_ADDR_W    (P_AXI_ADDR_W)
    ) u_dma_rd (
        .clk            (clk),
        .rst_n          (rst_int_n),
        .cmd_valid      (dma_rd_int_cmd_valid),
        .cmd_ready      (dma_rd_int_cmd_ready),
        .cmd_addr       (dma_rd_int_cmd_addr),
        .cmd_len        (dma_rd_int_cmd_len),
        .cmd_tag        (dma_rd_int_cmd_tag),
        .m_axi_arid     (m_axi_arid),
        .m_axi_araddr   (m_axi_araddr),
        .m_axi_arlen    (m_axi_arlen),
        .m_axi_arsize   (m_axi_arsize),
        .m_axi_arburst  (m_axi_arburst),
        .m_axi_arvalid  (m_axi_arvalid),
        .m_axi_arready  (m_axi_arready),
        .m_axi_rid      (m_axi_rid),
        .m_axi_rdata    (m_axi_rdata),
        .m_axi_rresp    (m_axi_rresp),
        .m_axi_rlast    (m_axi_rlast),
        .m_axi_rvalid   (m_axi_rvalid),
        .m_axi_rready   (m_axi_rready),
        .data_valid     (dma_rd_data_valid),
        .data_ready     (dma_rd_data_ready),
        .data_out       (dma_rd_data),
        .data_last      (dma_rd_data_last),
        .data_tag       (),
        .busy           (dma_rd_busy),
        .done           (dma_rd_done),
        .error          ()
    );

    // =========================================================================
    // AXI4 DMA Write Master
    // =========================================================================
    axi_dma_wr #(
        .AXI_DATA_W    (P_AXI_DATA_W),
        .AXI_ADDR_W    (P_AXI_ADDR_W)
    ) u_dma_wr (
        .clk            (clk),
        .rst_n          (rst_int_n),
        .cmd_valid      (dma_wr_int_cmd_valid),
        .cmd_ready      (dma_wr_int_cmd_ready),
        .cmd_addr       (dma_wr_int_cmd_addr),
        .cmd_len        (dma_wr_int_cmd_len),
        .cmd_tag        (dma_wr_int_cmd_tag),
        .m_axi_awid     (m_axi_awid),
        .m_axi_awaddr   (m_axi_awaddr),
        .m_axi_awlen    (m_axi_awlen),
        .m_axi_awsize   (m_axi_awsize),
        .m_axi_awburst  (m_axi_awburst),
        .m_axi_awvalid  (m_axi_awvalid),
        .m_axi_awready  (m_axi_awready),
        .m_axi_wdata    (m_axi_wdata),
        .m_axi_wstrb    (m_axi_wstrb),
        .m_axi_wlast    (m_axi_wlast),
        .m_axi_wvalid   (m_axi_wvalid),
        .m_axi_wready   (m_axi_wready),
        .m_axi_bid      (m_axi_bid),
        .m_axi_bresp    (m_axi_bresp),
        .m_axi_bvalid   (m_axi_bvalid),
        .m_axi_bready   (m_axi_bready),
        .data_valid     (dma_st_data_valid),
        .data_ready     (dma_wr_data_ready),
        .data_in        (dma_st_beat),
        .data_last      (dma_st_last_beat),
        .busy           (dma_wr_busy),
        .done           (dma_wr_done),
        .error          ()
    );

    // =========================================================================
    // UCODE SRAM (128-bit wide, single bank)
    // =========================================================================
    sram_dp #(
        .DEPTH (P_UCODE_DEPTH),
        .WIDTH (128)
    ) u_ucode_sram (
        .clk    (clk),
        .en_a   (uc_rd_en),
        .we_a   (1'b0),
        .addr_a (uc_rd_addr[$clog2(P_UCODE_DEPTH)-1:0]),
        .din_a  (128'b0),
        .dout_a (uc_rd_data),
        .en_b   (uc_wr_en),
        .we_b   (uc_wr_en),
        .addr_b (uc_wr_addr),
        .din_b  (uc_wr_data),
        .dout_b ()
    );

    // SRAM read valid (1-cycle latency)
    logic uc_rd_en_d;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) uc_rd_en_d <= 1'b0;
        else            uc_rd_en_d <= uc_rd_en;
    end
    assign uc_rd_valid = uc_rd_en_d;

    // =========================================================================
    // Microcode Fetch
    // =========================================================================
    ucode_fetch #(
        .INSTR_W     (128),
        .SRAM_ADDR_W (P_SRAM_ADDR_W)
    ) u_fetch (
        .clk            (clk),
        .rst_n          (rst_int_n),
        .start          (legacy_start_pulse),
        .stop           (1'b0),
        .ucode_base_addr({P_SRAM_ADDR_W{1'b0}}),
        .ucode_len      (reg_ucode_len[P_SRAM_ADDR_W-1:0]),
        .rd_en          (uc_rd_en),
        .rd_addr        (uc_rd_addr),
        .rd_data        (uc_rd_data),
        .rd_valid       (uc_rd_valid),
        .instr_valid    (fetch_instr_valid),
        .instr_ready    (fetch_instr_ready),
        .instr_data     (fetch_instr_data),
        .pc             (fetch_pc),
        .done           (fetch_done),
        .busy           ()
    );

    // =========================================================================
    // Microcode Decode & Dispatch
    // =========================================================================
    // Engines that share the GEMM byte SRAM (GEMM reads A/B and writes C,
    // DMA_LOAD writes, DMA_STORE reads) must not overlap: the SRAM ports have
    // no arbitration for concurrent access.  A GEMM command is therefore only
    // issued when the DMA engine is idle and vice versa; the decoder stalls
    // (instruction order is preserved) instead of running both at once.
    localparam logic [NUM_ENGINES-1:0] SRAM_USER_GEMM_BIT = NUM_ENGINES'(1) << ENG_GEMM;
    localparam logic [NUM_ENGINES-1:0] SRAM_USER_DMA_BIT  = NUM_ENGINES'(1) << ENG_DMA;
    // Engines that use the shared SRAM0 (and SRAM1) ports: GEMM, DMA,
    // softmax, layernorm, gelu, vec.  While one of them is busy no other one
    // may be issued (legacy programs also place BARRIERs between engines).
    localparam logic [NUM_ENGINES-1:0] SRAM_USER_BITS = NUM_ENGINES'(1) << ENG_GEMM | NUM_ENGINES'(1) << ENG_DMA
                                             | NUM_ENGINES'(1) << ENG_SOFTMAX | NUM_ENGINES'(1) << ENG_LAYERNORM
                                             | NUM_ENGINES'(1) << ENG_GELU | NUM_ENGINES'(1) << ENG_VEC
                                             | NUM_ENGINES'(1) << ENG_RMSNORM | NUM_ENGINES'(1) << ENG_ROPE;
    wire sram_user_busy = |(engine_busy & SRAM_USER_BITS);
    wire [NUM_ENGINES-1:0] can_issue_dec = can_issue
        & ~(sram_user_busy ? (SRAM_USER_BITS & ~engine_busy) : '0);
    // Pad can_issue to 8 bits: engines 6,7 not present, mark always free
    assign can_issue_8 = can_issue_dec;

    ucode_decode u_decode (
        .clk                (clk),
        .rst_n              (rst_int_n),
        .instr_valid        (fetch_instr_valid),
        .instr_data         (fetch_instr_data),
        .instr_ready        (fetch_instr_ready),
        // Scoreboard
        .can_issue          (can_issue_8),
        .all_idle           (all_idle),
        // GEMM
        .gemm_cmd_valid     (gemm_cmd_valid),
        .gemm_cmd_src0      (dec_gemm_src0),
        .gemm_cmd_src1      (dec_gemm_src1),
        .gemm_cmd_dst       (dec_gemm_dst),
        .gemm_cmd_m         (dec_gemm_m),
        .gemm_cmd_n         (dec_gemm_n),
        .gemm_cmd_k         (dec_gemm_k),
        .gemm_cmd_flags     (dec_gemm_flags),
        // Softmax
        .softmax_cmd_valid  (softmax_cmd_valid),
        .softmax_cmd_src0   (softmax_cmd_src0),
        .softmax_cmd_dst    (softmax_cmd_dst),
        .softmax_cmd_len    (softmax_cmd_len),
        .softmax_cmd_flags  (softmax_cmd_flags),
        // LayerNorm
        .layernorm_cmd_valid(layernorm_cmd_valid),
        .layernorm_cmd_src0 (layernorm_cmd_src0),
        .layernorm_cmd_dst  (layernorm_cmd_dst),
        .layernorm_cmd_len  (layernorm_cmd_len),
        .layernorm_cmd_flags(layernorm_cmd_flags),
        // GELU
        .gelu_cmd_valid     (gelu_cmd_valid),
        .gelu_cmd_src0      (gelu_cmd_src0),
        .gelu_cmd_dst       (gelu_cmd_dst),
        .gelu_cmd_len       (gelu_cmd_len),
        .gelu_cmd_flags     (gelu_cmd_flags),
        // Vec
        .vec_cmd_valid      (vec_cmd_valid),
        .vec_cmd_src0       (vec_cmd_src0),
        .vec_cmd_src1       (vec_cmd_src1),
        .vec_cmd_dst        (vec_cmd_dst),
        .vec_cmd_len        (vec_cmd_len),
        .vec_cmd_flags      (vec_cmd_flags),
        .vec_cmd_imm        (vec_cmd_imm),
        // DMA Read
        .dma_rd_cmd_valid   (dma_rd_cmd_valid),
        .dma_rd_cmd_src     (dec_dma_rd_src),
        .dma_rd_cmd_dst     (dec_dma_rd_dst),
        .dma_rd_cmd_len     (dec_dma_rd_len),
        .dma_rd_cmd_flags   (dec_dma_rd_flags),
        // DMA Write
        .dma_wr_cmd_valid   (dma_wr_cmd_valid),
        .dma_wr_cmd_src     (dec_dma_wr_src),
        .dma_wr_cmd_dst     (dec_dma_wr_dst),
        .dma_wr_cmd_len     (dec_dma_wr_len),
        .dma_wr_cmd_flags   (dec_dma_wr_flags),
        // KV
        .kv_cmd_valid       (kv_cmd_valid),
        .kv_cmd_opcode      (kv_cmd_opcode),
        .kv_cmd_src0        (kv_cmd_src0),
        .kv_cmd_dst         (kv_cmd_dst),
        .kv_cmd_len         (kv_cmd_len),
        .kv_cmd_flags       (kv_cmd_flags),
        .kv_cmd_imm         (kv_cmd_imm),
        // RMSNorm (unused in full top)
        .rmsnorm_cmd_valid  (rmsnorm_cmd_valid),
        .rmsnorm_cmd_src0   (rmsnorm_cmd_src0),
        .rmsnorm_cmd_dst    (rmsnorm_cmd_dst),
        .rmsnorm_cmd_len    (rmsnorm_cmd_len),
        .rmsnorm_cmd_gamma  (rmsnorm_cmd_gamma),
        // RoPE (unused in full top)
        .rope_cmd_valid     (rope_cmd_valid),
        .rope_cmd_src0      (rope_cmd_src0),
        .rope_cmd_dst       (rope_cmd_dst),
        .rope_cmd_num_rows  (rope_cmd_num_rows),
        .rope_cmd_head_dim  (rope_cmd_head_dim),
        .rope_cmd_pos_offset(rope_cmd_pos_offset),
        .rope_cmd_sin_base  (rope_cmd_sin_base),
        .rope_cmd_cos_base  (rope_cmd_cos_base),
        // SiLU mode (unused in full top)
        .silu_mode          (silu_mode),
        // Barrier
        .barrier_trigger    (barrier_trigger),
        // Scoreboard issue
        .issue_valid        (issue_valid),
        .issue_engine_id    (issue_engine_id),
        // Debug
        .decoded_instr      (decoded_instr),
        .program_end        (program_end)
    );

    // =========================================================================
    // Scoreboard
    // =========================================================================
    scoreboard #(
        .NUM_ENGINES (NUM_ENGINES)
    ) u_scoreboard (
        .clk              (clk),
        .rst_n            (rst_int_n),
        .issue_valid      (issue_valid),
        .issue_engine_id  (issue_engine_id),
        .engine_done      (engine_done_vec),
        .engine_busy      (engine_busy),
        .can_issue        (can_issue),
        .all_idle         (all_idle)
    );

    // =========================================================================
    // Barrier
    // =========================================================================
    barrier u_barrier (
        .clk      (clk),
        .rst_n    (rst_int_n),
        .trigger  (barrier_trigger),
        .all_idle (all_idle),
        .stall    (barrier_stall),
        .done     ()
    );

    // =========================================================================
    // DMA Command Translation -- three sources that are never active at the
    // same time:
    //   legacy decoder : OP_DMA_LOAD / OP_DMA_STORE, HBM address = base
    //                    register (flags[2:0]) + 16-bit offset
    //   graph_top      : OP_G_DMA_LOAD / OP_G_DMA_STORE, HBM address = the
    //                    32-bit ddr_addr of the tensor descriptor, SRAM
    //                    offset = its sram_addr (mod 1024 in the byte SRAM)
    //   graph loader   : program.bin / tdesc.bin image (HBM byte address)
    // The read engine's data consumer is chosen at command issue: the
    // byte-SRAM serializer (legacy and graph DMA) or the loader.
    // =========================================================================
    logic        gl_cmd_valid;          // loader -> read engine
    logic [31:0] gl_cmd_addr;
    logic [23:0] gl_cmd_len;
    logic        rd_to_loader;          // current read command belongs to the loader

    wire gp_dma_load  = gp_dma_cmd_valid && !gp_dma_direction && !gp_dma_strided;
    wire gp_dma_store = gp_dma_cmd_valid &&  gp_dma_direction && !gp_dma_strided;
    // graph_top holds dma_cmd_valid until dma_done: arm the bridge on the
    // rising edge only (the legacy decoder issues a single-cycle pulse)
    logic gp_dma_load_d, gp_dma_store_d;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            gp_dma_load_d  <= 1'b0;
            gp_dma_store_d <= 1'b0;
        end else begin
            gp_dma_load_d  <= gp_dma_load;
            gp_dma_store_d <= gp_dma_store;
        end
    end
    wire gp_dma_load_pulse  = gp_dma_load  && !gp_dma_load_d;
    wire gp_dma_store_pulse = gp_dma_store && !gp_dma_store_d;
    // Legacy DMA_LOAD targets: flags[7] = 1 selects SRAM1 as the destination
    // (HBM -> SRAM1); flags[7] = 1 together with flags[2:0] = 3'b111 is the
    // SRAM0 -> SRAM1 block copy (no AXI transaction, handled by the copy FSM).
    wire legacy_dma_cp    = !graph_mode && dma_rd_cmd_valid && dec_dma_rd_flags[7] && (dec_dma_rd_flags[2:0] == 3'b111);
    wire dma_ld_cmd_valid = graph_mode ? gp_dma_load_pulse  : (dma_rd_cmd_valid && !legacy_dma_cp);
    wire [15:0] dma_ld_cmd_dst = graph_mode ? gp_dma_sram_addr : dec_dma_rd_dst;
    wire [15:0] dma_ld_cmd_len = graph_mode ? gp_dma_length   : dec_dma_rd_len;
    wire dma_st_cmd_valid = graph_mode ? gp_dma_store_pulse : dma_wr_cmd_valid;
    wire [15:0] dma_st_cmd_src = graph_mode ? gp_dma_sram_addr : dec_dma_wr_src;
    wire [15:0] dma_st_cmd_len = graph_mode ? gp_dma_length   : dec_dma_wr_len;

    always_comb begin
        dma_rd_int_cmd_valid = gl_cmd_valid;
        dma_rd_int_cmd_addr  = gl_cmd_addr;
        dma_rd_int_cmd_len   = gl_cmd_len;
        dma_rd_int_cmd_tag   = 4'd0;
        if (!gl_cmd_valid) begin
            if (graph_mode) begin
                dma_rd_int_cmd_valid = gp_dma_load;
                dma_rd_int_cmd_addr  = gp_dma_ddr_addr;
                dma_rd_int_cmd_len   = {8'b0, gp_dma_length};
            end else begin
                dma_rd_int_cmd_valid = dma_rd_cmd_valid && !legacy_dma_cp;   // copy: no AXI read
                case (dec_dma_rd_flags[2:0])
                    3'd0:    dma_rd_int_cmd_addr = reg_ddr_base_act + {16'b0, dec_dma_rd_src};
                    3'd1:    dma_rd_int_cmd_addr = reg_ddr_base_wgt + {16'b0, dec_dma_rd_src};
                    3'd2:    dma_rd_int_cmd_addr = reg_ddr_base_kv  + {16'b0, dec_dma_rd_src};
                    3'd4:    dma_rd_int_cmd_addr = reg_ucode_base   + {16'b0, dec_dma_rd_src};
                    default: dma_rd_int_cmd_addr = reg_ddr_base_act + {16'b0, dec_dma_rd_src};
                endcase
                dma_rd_int_cmd_len = {8'b0, dec_dma_rd_len};
                dma_rd_int_cmd_tag = dec_dma_rd_flags[6:3];
            end
        end
    end

    always_comb begin
        if (graph_mode) begin
            dma_wr_int_cmd_valid = gp_dma_store;
            dma_wr_int_cmd_addr  = gp_dma_ddr_addr;
            dma_wr_int_cmd_len   = {8'b0, gp_dma_length};
            dma_wr_int_cmd_tag   = 4'd0;
        end else begin
            dma_wr_int_cmd_valid = dma_wr_cmd_valid;
            case (dec_dma_wr_flags[2:0])
                3'd0:    dma_wr_int_cmd_addr = reg_ddr_base_act + {16'b0, dec_dma_wr_dst};
                3'd3:    dma_wr_int_cmd_addr = reg_ddr_base_out + {16'b0, dec_dma_wr_dst};
                default: dma_wr_int_cmd_addr = reg_ddr_base_out + {16'b0, dec_dma_wr_dst};
            endcase
            dma_wr_int_cmd_len = {8'b0, dec_dma_wr_len};
            dma_wr_int_cmd_tag = dec_dma_wr_flags[6:3];
        end
    end

    // Which consumer owns the beats of the current read command
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n)
            rd_to_loader <= 1'b0;
        else if (dma_rd_int_cmd_valid && dma_rd_int_cmd_ready)
            rd_to_loader <= gl_cmd_valid;
    end

    // =========================================================================
    // DMA <-> GEMM byte SRAM bridge
    //
    // OP_DMA_LOAD  (axi_dma_rd): one 128-bit beat is shifted into the byte
    //   SRAM at 1 byte per cycle.  dma_rd_data_ready is asserted only in the
    //   cycle of the last valid byte, so the AXI read engine holds the beat
    //   and accepts the next one after the whole beat has been stored.
    // OP_DMA_STORE (axi_dma_wr): bytes are read from the SRAM (1-cycle read
    //   latency) and assembled into a beat; the beat is held on data_in with
    //   data_valid until the write engine takes it (data_ready).
    //
    // Address/length fields come from the decoder at command issue:
    //   DMA_LOAD : dst = SRAM byte offset, N = byte count (flags[2:0] selects
    //              the HBM base register for src0)
    //   DMA_STORE: src0 = SRAM byte offset, N = byte count (flags[2:0]
    //              selects the HBM base register for dst)
    // The SRAM is 1024 bytes: offsets are taken modulo 1024 and a command
    // must not run past the region it owns.
    // =========================================================================
    localparam int DMA_BYTES_PER_BEAT = P_AXI_DATA_W / 8;               // 16
    localparam int DMA_BEAT_SHIFT     = $clog2(DMA_BYTES_PER_BEAT);     // 4

    // ---- DMA_LOAD: AXI read beat -> SRAM bytes ----------------------------
    logic        dma_ld_active;
    logic [15:0] dma_ld_base;
    logic [23:0] dma_ld_len, dma_ld_cnt, dma_ld_beats;
    logic [4:0]  dma_ld_b;
    // Bytes in the current beat.  The value is registered (at command accept
    // and at every beat end, for the next beat) so that the beat counter's
    // subtractor is not in the path to the AXI R-ready pin: rready = beat &&
    // (b == nb_q - 1), two registers and a compare.
    function automatic logic [4:0] dma_ld_nb_of(input logic [23:0] len, input logic [23:0] beats);
        automatic logic [23:0] rem = len - (beats << DMA_BEAT_SHIFT);
        dma_ld_nb_of = (rem >= DMA_BYTES_PER_BEAT) ? 5'(DMA_BYTES_PER_BEAT) : rem[4:0];
    endfunction
    logic [4:0]  dma_ld_nb_q;
    wire         dma_ld_beat     = dma_ld_active && dma_rd_data_valid && !rd_to_loader;
    wire         dma_ld_last_b   = (dma_ld_b == dma_ld_nb_q - 5'd1);
    wire        dma_ld_wr_req  = dma_ld_beat;
    wire [15:0] dma_ld_wr_addr = dma_ld_base + 16'(dma_ld_cnt[15:0]);
    wire [7:0]  dma_ld_wr_data = dma_rd_data[dma_ld_b * 8 +: 8];

    // The loader accepts beats itself (gl_accept); it never runs together
    // with a DMA_LOAD through the serializer.
    wire         gl_accept;
    assign dma_rd_data_ready = rd_to_loader ? gl_accept : (dma_ld_beat && dma_ld_last_b);

    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            dma_ld_active <= 1'b0;
            dma_ld_base   <= '0;
            dma_ld_len    <= '0;
            dma_ld_cnt    <= '0;
            dma_ld_beats  <= '0;
            dma_ld_b      <= '0;
            dma_ld_to_sram1 <= 1'b0;
        end else if (dma_ld_cmd_valid) begin
            // New command (the read engine accepts it in the same cycle)
            dma_ld_active <= (dma_ld_cmd_len != 16'd0);
            dma_ld_base   <= dma_ld_cmd_dst[15:0];
            dma_ld_len    <= {8'b0, dma_ld_cmd_len};
            dma_ld_cnt    <= '0;
            dma_ld_beats  <= '0;
            dma_ld_b      <= '0;
            dma_ld_nb_q   <= dma_ld_nb_of({8'b0, dma_ld_cmd_len}, 24'd0);   // new length, not the old register
            dma_ld_to_sram1 <= !graph_mode && dec_dma_rd_flags[7];
        end else if (dma_ld_beat) begin
            // One SRAM byte per cycle.  The write of the last byte is
            // requested in the handshake cycle and commits at the next clock
            // edge, the edge from which the read engine reports done.
            dma_ld_cnt <= dma_ld_cnt + 24'd1;
            if (dma_ld_last_b) begin
                dma_ld_b     <= '0;
                dma_ld_beats <= dma_ld_beats + 24'd1;
                dma_ld_nb_q  <= dma_ld_nb_of(dma_ld_len, dma_ld_beats + 24'd1);   // next beat's byte count
                if (dma_rd_data_last)
                    dma_ld_active <= 1'b0;
            end else begin
                dma_ld_b <= dma_ld_b + 5'd1;
            end
        end
    end

    // ---- DMA_STORE: SRAM bytes -> AXI write beat -------------------------
    typedef enum logic [1:0] { DD_IDLE, DD_FILL, DD_SEND } dma_st_state_t;
    dma_st_state_t           dma_st_state;
    logic [15:0]             dma_st_base;
    logic [23:0]             dma_st_len, dma_st_beat_cnt, dma_st_total_beats;
    logic [4:0]              dma_st_k;          // byte being filled in the beat
    logic [2:0]              dma_st_c;          // trailing capture cycles of a beat
    wire [23:0] dma_st_beat_rem = dma_st_len - (dma_st_beat_cnt << DMA_BEAT_SHIFT);
    wire [4:0]  dma_st_nb       = (dma_st_beat_rem >= DMA_BYTES_PER_BEAT)
                                 ? 5'(DMA_BYTES_PER_BEAT) : dma_st_beat_rem[4:0];
    // The read request is registered before it drives the SRAM port: the
    // request for byte k is latched in the cycle DD_FILL issues it, the SRAM
    // sees it one cycle later and the data arrives in the cycle the next
    // byte is issued, where DD_FILL captures it.  Throughput stays one byte
    // per cycle; the long combinational path from the DMA store registers
    // into the 16 BRAM address/enable pins is cut.
    logic        dma_st_rd_en_q;
    logic [15:0] dma_st_rd_addr_q;
    wire         dma_st_rd_issue = (dma_st_state == DD_FILL) && (dma_st_k < dma_st_nb);
    wire [15:0]  dma_st_rd_addr  = dma_st_base + 16'(dma_st_beat_cnt[11:0] << DMA_BEAT_SHIFT)
                                  + 16'(dma_st_k);
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            dma_st_rd_en_q   <= 1'b0;
            dma_st_rd_addr_q <= '0;
        end else begin
            dma_st_rd_en_q   <= dma_st_rd_issue;
            dma_st_rd_addr_q <= dma_st_rd_addr;
        end
    end
    assign dma_st_data_valid = (dma_st_state == DD_SEND);
    assign dma_st_last_beat  = (dma_st_beat_cnt == dma_st_total_beats - 24'd1);

    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            dma_st_state       <= DD_IDLE;
            dma_st_base        <= '0;
            dma_st_len         <= '0;
            dma_st_beat_cnt    <= '0;
            dma_st_total_beats <= '0;
            dma_st_k           <= '0;
            dma_st_c           <= '0;
            dma_st_beat        <= '0;
        end else if (dma_st_cmd_valid) begin
            // New command; a zero length needs no beat (the write engine
            // finishes by itself).
            dma_st_base        <= dma_st_cmd_src[15:0];
            dma_st_len         <= {8'b0, dma_st_cmd_len};
            dma_st_beat_cnt    <= '0;
            dma_st_total_beats <= (dma_st_cmd_len >> DMA_BEAT_SHIFT)
                                + ((dma_st_cmd_len[DMA_BEAT_SHIFT-1:0] != '0) ? 24'd1 : 24'd0);
            dma_st_k           <= '0;
            dma_st_c           <= '0;
            dma_st_state       <= (dma_st_cmd_len != 16'd0) ? DD_FILL : DD_IDLE;
        end else begin
            case (dma_st_state)
                DD_FILL: begin
                    // The request for byte k is registered in this cycle, the
                    // SRAM sees it next cycle and its data is valid two cycles
                    // after issue: while byte k is issued, byte k-2 is captured.
                    // Two more cycles at the end capture the last two bytes, so
                    // a beat takes nb + 2 cycles instead of nb + 1.
                    if (dma_st_k < dma_st_nb) begin
                        if (dma_st_k >= 5'd2)
                            dma_st_beat[(dma_st_k - 5'd2) * 8 +: 8] <= gemm_sram_dout;
                        dma_st_k <= dma_st_k + 5'd1;
                    end else if (dma_st_c < 5'd2) begin
                        if (dma_st_nb >= 5'd2 || dma_st_c == 5'd1)
                            dma_st_beat[(dma_st_nb - 5'd2 + dma_st_c) * 8 +: 8] <= gemm_sram_dout;
                        dma_st_c <= dma_st_c + 5'd1;
                    end else begin
                        dma_st_state <= DD_SEND;
                    end
                end
                DD_SEND: begin
                    if (dma_wr_data_ready) begin
                        dma_st_beat_cnt <= dma_st_beat_cnt + 24'd1;
                        if (dma_st_beat_cnt == dma_st_total_beats - 24'd1)
                            dma_st_state <= DD_IDLE;
                        else begin
                            dma_st_k     <= '0;
                            dma_st_c     <= '0;
                            dma_st_state <= DD_FILL;
                        end
                    end
                end
                default: dma_st_state <= DD_IDLE;
            endcase
        end
    end

    // =========================================================================
    // GEMM engine: gemm_ctrl + systolic array + 64 KB byte SRAM
    //   A @0x000 (256 B)   B @0x100 (256 B)   C @0x200 (256 B)   spare 0x300..
    //
    // The byte SRAM is written by gemm_ctrl (results) or by the host through
    // the debug port (REG_GEMM_SADDR / SDATA / SCTRL), and read by gemm_ctrl
    // (A and B tiles) or by the debug port.  gemm_ctrl has priority on both
    // ports, and debug writes are dropped while the engine is busy, so the
    // debug port must only be used while STATUS.busy is clear.
    // =========================================================================
    logic                       gm_rd_en, gm_wr_en;
    logic [15:0]                gm_rd_addr, gm_wr_addr;
    logic [7:0]                 gm_rd_data, gm_wr_data;
    logic                       gm_acc_rd_en, gm_acc_wr_en;
    logic [7:0]                 gm_acc_rd_addr, gm_acc_wr_addr;
    logic signed [P_ACC_W-1:0]  gm_acc_rd_data, gm_acc_wr_data;
    logic                       gm_sa_clear, gm_sa_en, gm_dtype_fp16;
    logic signed [P_DATA_W-1:0] gm_a_col [ARRAY_M];
    logic signed [P_DATA_W-1:0] gm_b_row [ARRAY_N];
    logic signed [15:0]         gm_a_col_fp16 [ARRAY_M];
    logic signed [15:0]         gm_b_row_fp16 [ARRAY_N];
    logic signed [P_ACC_W-1:0]  gm_acc [ARRAY_M][ARRAY_N];
    logic                       gm_done;

    // SRAM port arbitration, priority gemm_ctrl > DMA bridge > debug port.
    //
    // The ports are NOT arbitrated for concurrent access.  Engines that share
    // this SRAM (GEMM, DMA_LOAD, DMA_STORE) are issued one at a time (see
    // can_issue_dec), so the first two sources are never active together and
    // the priority only decides who wins if that rule is ever violated.
    // Debug accesses (REG_GEMM_SADDR / SDATA / SCTRL) are dropped while GEMM
    // or the DMA bridge is active: a dropped write has no effect and a
    // dropped read leaves REG_GEMM_SRDATA unchanged.  Use the debug port only
    // while STATUS.busy is clear.
    // The graph dispatcher's element-wise unit (ADD/MUL/RELU/...) also uses
    // the byte SRAM, one byte per access with the 1-cycle read latency of
    // sram_dp; it only runs in graph mode where the dispatcher executes one
    // op at a time, so it never overlaps GEMM or the DMA bridge.  The debug
    // port is closed while graph mode is selected.
    wire        gp_ew_rd_en, gp_ew_wr_en;
    wire [15:0] gp_ew_rd_addr, gp_ew_wr_addr;
    wire [7:0]  gp_ew_wr_data;
    wire [7:0]  gp_ew_rd_data;
    assign gp_ew_rd_data = gemm_sram_dout;
    wire        gemm_dbg_rd   = gemm_srd & dbg_ok;
    wire        gemm_dbg_wr   = gemm_swr & dbg_ok;
    // Operator-engine SRAM port signals (declared here for the arbitration below)
    logic        sm_rd_en, sm_wr_en, sm_busy, sm_scr_wr_en, sm_scr_rd_en;
    logic [15:0] sm_rd_addr, sm_wr_addr, sm_scr_wr_addr, sm_scr_rd_addr;
    logic [7:0]  sm_wr_data;
    logic [15:0] sm_scr_wr_data, sm_scr_rd_data;
    logic        re_rd_en, re_wr_en;
    logic [15:0] re_rd_addr, re_wr_addr;
    logic [7:0]  re_wr_data;
    logic        me_rd_en, me_wr_en;
    logic [15:0] me_rd_addr, me_wr_addr;
    logic [7:0]  me_wr_data;
    logic        ga_rd_en, ga_wr_en;
    logic [15:0] ga_rd_addr, ga_wr_addr;
    logic [7:0]  ga_wr_data;
    logic        sl_rd_en, sl_wr_en;
    logic [15:0] sl_rd_addr, sl_wr_addr;
    logic [7:0]  sl_wr_data;
    logic        ct_rd_en, ct_wr_en;
    logic [15:0] ct_rd_addr, ct_wr_addr;
    logic [7:0]  ct_wr_data;
    logic        ap_rd_en, ap_wr_en;
    logic [15:0] ap_rd_addr, ap_wr_addr;
    logic [7:0]  ap_wr_data;
    logic        mp_rd_en, mp_wr_en;
    logic [15:0] mp_rd_addr, mp_wr_addr;
    logic [7:0]  mp_wr_data;
    logic        pd_rd_en, pd_wr_en;
    logic [15:0] pd_rd_addr, pd_wr_addr;
    logic [7:0]  pd_wr_data;
    logic        rz_rd_en, rz_wr_en;
    logic [15:0] rz_rd_addr, rz_wr_addr;
    logic [7:0]  rz_wr_data;
    logic        ca_rd_en, ca_wr_en;
    logic [15:0] ca_rd_addr, ca_wr_addr;
    logic [7:0]  ca_wr_data;

    // Data SRAM port arbitration.  Priority (read and write alike):
    //   graph element-wise > GEMM > softmax > reduce > math > gather > slice >
    //   concat > avgpool > maxpool > pad > resize > cast > DMA bridge > debug.
    // The ports are not arbitrated for concurrent access: the serial
    // dispatcher runs one op at a time, GEMM and DMA never overlap, and the
    // debug port is closed in graph mode; the priority only decides who wins
    // if that rule is ever violated.
    // The eleven engines are mutually exclusive (the serial dispatcher runs
    // one op at a time), so their ports are simply OR-ed: per engine an
    // AND with its own enable plus one OR tree.  No select chain is needed
    // between engines; this keeps the engine registers two or three logic
    // levels from the shared SRAM pins.  Priority against the element-wise
    // op, GEMM, the DMA bridge and the debug port is kept below.
    wire        eng_rd_en   = sm_rd_en | re_rd_en | me_rd_en | ga_rd_en | sl_rd_en | ct_rd_en |
                              ap_rd_en | mp_rd_en | pd_rd_en | rz_rd_en | ca_rd_en;
    wire [15:0] eng_rd_addr = ({16{sm_rd_en}} & sm_rd_addr) | ({16{re_rd_en}} & re_rd_addr) |
                              ({16{me_rd_en}} & me_rd_addr) | ({16{ga_rd_en}} & ga_rd_addr) |
                              ({16{sl_rd_en}} & sl_rd_addr) | ({16{ct_rd_en}} & ct_rd_addr) |
                              ({16{ap_rd_en}} & ap_rd_addr) | ({16{mp_rd_en}} & mp_rd_addr) |
                              ({16{pd_rd_en}} & pd_rd_addr) | ({16{rz_rd_en}} & rz_rd_addr) |
                              ({16{ca_rd_en}} & ca_rd_addr);
    wire        eng_wr_en   = sm_wr_en | re_wr_en | me_wr_en | ga_wr_en | sl_wr_en | ct_wr_en |
                              ap_wr_en | mp_wr_en | pd_wr_en | rz_wr_en | ca_wr_en;
    wire [15:0] eng_wr_addr = ({16{sm_wr_en}} & sm_wr_addr) | ({16{re_wr_en}} & re_wr_addr) |
                              ({16{me_wr_en}} & me_wr_addr) | ({16{ga_wr_en}} & ga_wr_addr) |
                              ({16{sl_wr_en}} & sl_wr_addr) | ({16{ct_wr_en}} & ct_wr_addr) |
                              ({16{ap_wr_en}} & ap_wr_addr) | ({16{mp_wr_en}} & mp_wr_addr) |
                              ({16{pd_wr_en}} & pd_wr_addr) | ({16{rz_wr_en}} & rz_wr_addr) |
                              ({16{ca_wr_en}} & ca_wr_addr);
    wire [7:0]  eng_wr_data = ({8{sm_wr_en}} & sm_wr_data) | ({8{re_wr_en}} & re_wr_data) |
                              ({8{me_wr_en}} & me_wr_data) | ({8{ga_wr_en}} & ga_wr_data) |
                              ({8{sl_wr_en}} & sl_wr_data) | ({8{ct_wr_en}} & ct_wr_data) |
                              ({8{ap_wr_en}} & ap_wr_data) | ({8{mp_wr_en}} & mp_wr_data) |
                              ({8{pd_wr_en}} & pd_wr_data) | ({8{rz_wr_en}} & rz_wr_data) |
                              ({8{ca_wr_en}} & ca_wr_data);
    // The debug port must only be used while STATUS.busy is clear and no
    // engine is accessing the SRAM.
    // Legacy (ucode) engines share SRAM0: layernorm.rd0, gelu.rd, vec.rd0 and
    // the SRAM0 -> SRAM1 copy read; layernorm / gelu / vec write.  The legacy
    // programs separate engines with BARRIER and the scoreboard serialises
    // commands, so the users are mutually exclusive and an OR tree is enough.
    wire        legacy_rd_en   = ln_rd0_en | ge_rd_en | ve_rd0_en | rn_rd0_en | rp_rd0_en | kv_rd_en | dma_cp_rd_en_q;
    wire [15:0] legacy_rd_addr = ({16{ln_rd0_en}}      & ln_rd0_addr)  | ({16{ge_rd_en}} & ge_rd_addr) |
                                 ({16{ve_rd0_en}}      & ve_rd0_addr)  | ({16{rn_rd0_en}} & rn_rd0_addr) |
                                 ({16{rp_rd0_en}}      & rp_rd0_addr)  | ({16{kv_rd_en}} & kv_rd_addr) |
                                 ({16{dma_cp_rd_en_q}} & dma_cp_rd_addr_q);
    wire        legacy_wr_en   = ln_wr_en | ge_wr_en | ve_wr_en | rn_wr_en | rp_wr_en | kv_wr_en;
    wire [15:0] legacy_wr_addr = ({16{ln_wr_en}} & ln_wr_addr) | ({16{ge_wr_en}} & ge_wr_addr) | ({16{ve_wr_en}} & ve_wr_addr) |
                                 ({16{rn_wr_en}} & rn_wr_addr) | ({16{rp_wr_en}} & rp_wr_addr) | ({16{kv_wr_en}} & kv_wr_addr);
    wire [7:0]  legacy_wr_data = ({8{ln_wr_en}} & ln_wr_data) | ({8{ge_wr_en}} & ge_wr_data) | ({8{ve_wr_en}} & ve_wr_data) |
                                 ({8{rn_wr_en}} & rn_wr_data) | ({8{rp_wr_en}} & rp_wr_data) | ({8{kv_wr_en}} & kv_wr_data);
    // a legacy HBM -> SRAM1 load must not write SRAM0
    wire        dma_ld_wr_sram0 = dma_ld_wr_req & ~dma_ld_to_sram1;
    assign dbg_ok = ~gm_busy & ~dma_ld_active & (dma_st_state == DD_IDLE) & ~graph_mode & ~eng_wr_en & ~eng_rd_en
                    & ~legacy_rd_en & ~legacy_wr_en & ~dma_cp_active;
    wire        gemm_sram_rd_en   = gp_ew_rd_en | gm_rd_en | eng_rd_en | legacy_rd_en | dma_st_rd_en_q | gemm_dbg_rd;
    wire [15:0] gemm_sram_rd_addr = gp_ew_rd_en     ? gp_ew_rd_addr
                                  : gm_rd_en       ? gm_rd_addr
                                  : eng_rd_en      ? eng_rd_addr
                                  : legacy_rd_en   ? legacy_rd_addr
                                  : dma_st_rd_en_q ? dma_st_rd_addr_q
                                  :                 gemm_saddr;
    wire        gemm_sram_wr_en   = gp_ew_wr_en | gm_wr_en | eng_wr_en | legacy_wr_en | dma_ld_wr_sram0 | gemm_dbg_wr;
    wire [15:0] gemm_sram_wr_addr = gp_ew_wr_en     ? gp_ew_wr_addr
                                  : gm_wr_en       ? gm_wr_addr
                                  : eng_wr_en      ? eng_wr_addr
                                  : legacy_wr_en   ? legacy_wr_addr
                                  : dma_ld_wr_sram0 ? dma_ld_wr_addr
                                  :                 gemm_saddr;
    wire [7:0]  gemm_sram_wr_data = gp_ew_wr_en     ? gp_ew_wr_data
                                  : gm_wr_en       ? gm_wr_data
                                  : eng_wr_en      ? eng_wr_data
                                  : legacy_wr_en   ? legacy_wr_data
                                  : dma_ld_wr_sram0 ? dma_ld_wr_data
                                  :                 gemm_sdata;
    // Write port register stage: the DMA byte mux and the debug data register
    // end at a flip-flop instead of the SRAM data pin.  A write requested in
    // cycle T is committed at the end of cycle T.
    // No clock gating on the write register stage: the BRAM write enable is
    // driven by the register itself, not by a BUFGCE whose enable logic sits
    // on the engine write-enable cones.
    (* gated_clock = "false" *) logic       sram_we_q;
    (* gated_clock = "false" *) logic [15:0] sram_addr_q;
    (* gated_clock = "false" *) logic [7:0]  sram_din_q;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            sram_we_q   <= 1'b0;
            sram_addr_q <= '0;
            sram_din_q  <= '0;
        end else begin
            sram_we_q   <= gemm_sram_wr_en;
            sram_addr_q <= gemm_sram_wr_addr;
            sram_din_q  <= gemm_sram_wr_data;
        end
    end

    assign gm_rd_data  = gemm_sram_dout;   // gemm_ctrl samples one cycle after gm_rd_en
    assign gemm_srdata = gemm_sram_dout;   // u_regs captures one cycle after gemm_srd

    // 64 KB byte SRAM: the only on-chip data memory (A/B/C tiles of GEMM,
    // DMA_LOAD/STORE targets, graph tensors).  16-bit byte addresses.
    sram_dp #(
        .DEPTH (65536),
        .WIDTH (8)
    ) u_gemm_sram (
        .clk    (clk),
        .en_a   (gemm_sram_rd_en),
        .we_a   (1'b0),
        .addr_a (gemm_sram_rd_addr),
        .din_a  (8'd0),
        .dout_a (gemm_sram_dout),
        .en_b   (sram_we_q),
        .we_b   (sram_we_q),
        .addr_b (sram_addr_q),
        .din_b  (sram_din_q),
        .dout_b ()
    );

    // ACC SRAM: int32 partial sums across K tiles (used when K > 16)
    sram_dp #(
        .DEPTH (256),
        .WIDTH (32)
    ) u_gemm_acc_sram (
        .clk    (clk),
        .en_a   (gm_acc_rd_en),
        .we_a   (1'b0),
        .addr_a (gm_acc_rd_addr),
        .din_a  (32'd0),
        .dout_a (gm_acc_rd_data),
        .en_b   (gm_acc_wr_en),
        .we_b   (gm_acc_wr_en),
        .addr_b (gm_acc_wr_addr),
        .din_b  (gm_acc_wr_data),
        .dout_b ()
    );

    gemm_ctrl #(
        .ARRAY_M     (ARRAY_M),
        .ARRAY_N     (ARRAY_N),
        .DATA_W      (P_DATA_W),
        .ACC_W       (P_ACC_W),
        .SRAM_ADDR_W (16)
    ) u_gemm_ctrl (
        .clk            (clk),
        .rst_n          (rst_int_n),
        .cmd_valid      (graph_mode ? (gp_gm_cmd_valid && gp_gm_dtype_ok) : gemm_cmd_valid),
        .cmd_src0       (graph_mode ? gp_gm_src0 : dec_gemm_src0),
        .cmd_src1       (graph_mode ? gp_gm_src1 : dec_gemm_src1),
        .cmd_dst        (graph_mode ? gp_gm_dst  : dec_gemm_dst),
        .cmd_M          (graph_mode ? gp_gm_m    : dec_gemm_m),
        .cmd_N          (graph_mode ? gp_gm_n    : dec_gemm_n),
        .cmd_K          (graph_mode ? gp_gm_k    : dec_gemm_k),
        .cmd_flags      (graph_mode ? gp_gm_flags : dec_gemm_flags),
        .cmd_imm        (graph_mode ? gp_gm_imm   : decoded_instr.imm),   // legacy: requant shift/scale from the instruction
        .cmd_dtype      (1'b0),        // INT8 only: see the note next to graph_dtype_err
        .sram_rd_en     (gm_rd_en),
        .sram_rd_addr   (gm_rd_addr),
        .sram_rd_data   (gm_rd_data),
        .sram_wr_en     (gm_wr_en),
        .sram_wr_addr   (gm_wr_addr),
        .sram_wr_data   (gm_wr_data),
        .acc_rd_en      (gm_acc_rd_en),
        .acc_rd_addr    (gm_acc_rd_addr),
        .acc_rd_data    (gm_acc_rd_data),
        .acc_wr_en      (gm_acc_wr_en),
        .acc_wr_addr    (gm_acc_wr_addr),
        .acc_wr_data    (gm_acc_wr_data),
        .sa_clear       (gm_sa_clear),
        .sa_en          (gm_sa_en),
        .sa_a_col       (gm_a_col),
        .sa_b_row       (gm_b_row),
        .sa_acc         (gm_acc),
        .dtype_fp16     (gm_dtype_fp16),
        .sa_a_col_fp16  (gm_a_col_fp16),
        .sa_b_row_fp16  (gm_b_row_fp16),
        .busy           (gm_busy),
        .done           (gm_done),
        .dbg_c_base     ()
    );

    // Systolic array: A flows east, B flows south.  dtype_fp16 and both FP16
    // vectors are driven by gemm_ctrl on purpose: with dtype_fp16 left
    // undriven the array selects the FP16 MACs and every INT8 result is 0.
    systolic_array #(
        .M      (ARRAY_M),
        .N      (ARRAY_N),
        .DATA_W (P_DATA_W),
        .ACC_W  (P_ACC_W)
    ) u_systolic (
        .clk          (clk),
        .rst_n        (rst_int_n),
        .clear_acc    (gm_sa_clear),
        .en           (gm_sa_en),
        .dtype_fp16   (gm_dtype_fp16),
        .a_col        (gm_a_col),
        .b_row        (gm_b_row),
        .a_col_fp16   (gm_a_col_fp16),
        .b_row_fp16   (gm_b_row_fp16),
        .acc_out      (gm_acc),
        .acc_valid    ()
    );

    // gemm_ctrl pulses done for one cycle in ST_DONE
    assign gemm_done = gm_done;

    // =========================================================================
    // Graph mode: program / tensor-descriptor loader, program SRAM, tensor
    // table and graph_top.
    //
    // START in graph mode (REG_EXEC_MODE[0] = 1) first runs the loader:
    //   1. program.bin : REG_PROG_ADDR / REG_PROG_LEN bytes from HBM.  One
    //      128-bit AXI beat is one instruction word, written to u_prog_sram
    //      at word 0, 1, 2, ...  REG_PROG_LEN is a byte count (multiple of 16).
    //   2. tdesc.bin   : REG_TD_ADDR / REG_TD_LEN bytes from HBM.  Two beats
    //      form one 256-bit tensor descriptor (low beat first), written to
    //      entry 0, 1, ...  REG_TD_LEN is a byte count (multiple of 32).
    // Then graph_top.start is pulsed with prog_len = instruction count.
    // STATUS.busy covers the loader and graph_top, STATUS.done follows the
    // graph done latch, STATUS.error is the dispatcher error flag (or an
    // unsupported strided DMA).  REG_EXEC_MODE[1] selects the scheduler:
    // 0 = serial, 1 = overlap.  The 1 KB byte SRAM is the only data memory
    // in this build, so tensor descriptors must keep every tensor below
    // 1024 bytes and the scheduler must be serial.
    // =========================================================================
    typedef enum logic [2:0] { GL_IDLE, GL_CMD, GL_DATA, GL_LAST, GL_START } gl_state_t;
    gl_state_t  gl_state;
    logic [31:0] gl_addr;
    logic [23:0] gl_len, gl_cnt;
    logic [15:0] gl_word;            // program word index / TD entry index
    logic        gl_td_phase;        // 0 = program, 1 = tensor descriptors
    logic        gl_half;            // TD: 0 = low beat expected, 1 = high beat
    logic [127:0] gl_cap, gl_lo;     // captured beat / TD low half
    logic        gl_writing;         // SRAM write of the last captured beat
    logic        gl_wr_entry;        // the captured TD beat completes an entry
    // The write address drives the program SRAM and tensor table BRAM
    // columns; replicate it so no long route runs from one register to a
    // distant BRAM address pin.
    (* max_fanout = 4 *) logic [15:0] gl_waddr;   // write address latched with the capture
    logic [15:0] graph_prog_len;
    logic        graph_start_r;
    assign       gl_busy = (gl_state != GL_IDLE);
    wire         graph_start_req = start_pulse && graph_mode;
    // One beat every other cycle: capture from the AXI R channel, then
    // write the captured register (no combinational path into the SRAM).
    assign gl_accept = (gl_state == GL_DATA) && dma_rd_data_valid && !gl_writing;
    wire gl_prog_we = gl_writing && !gl_td_phase;
    wire gl_td_we   = gl_writing &&  gl_td_phase && gl_wr_entry;
    wire [255:0] gl_td_word = {gl_cap, gl_lo};

    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            gl_state       <= GL_IDLE;
            gl_addr        <= '0;
            gl_len         <= '0;
            gl_cnt         <= '0;
            gl_word        <= '0;
            gl_td_phase    <= 1'b0;
            gl_half        <= 1'b0;
            gl_cap         <= '0;
            gl_lo          <= '0;
            gl_writing      <= 1'b0;
            gl_wr_entry     <= 1'b0;
            gl_waddr        <= '0;
            graph_prog_len <= '0;
            graph_start_r  <= 1'b0;
        end else begin
            graph_start_r <= 1'b0;
            case (gl_state)
                GL_IDLE: begin
                    if (graph_start_req) begin
                        gl_addr        <= reg_prog_addr;
                        gl_len         <= reg_prog_len[23:0];
                        gl_cnt         <= '0;
                        gl_word        <= '0;
                        gl_td_phase    <= 1'b0;
                        gl_half        <= 1'b0;
                        gl_writing     <= 1'b0;
                        graph_prog_len <= {12'd0, reg_prog_len[19:4]};   // bytes / 16
                        gl_state       <= GL_CMD;
                    end
                end
                GL_CMD: begin
                    // The command is held until the idle read engine takes it
                    if (dma_rd_int_cmd_ready) begin
                        gl_cnt   <= '0;
                        gl_state <= (gl_len == 24'd0) ? GL_LAST : GL_DATA;
                    end
                end
                GL_DATA: begin
                    if (gl_writing) begin
                        gl_writing  <= 1'b0;
                        gl_wr_entry <= 1'b0;
                    end else if (dma_rd_data_valid) begin
                        // gl_accept: this beat is taken now and written in the
                        // next cycle while the following beat is already
                        // presented.
                        gl_cap     <= dma_rd_data;
                        gl_writing <= 1'b1;
                        gl_waddr   <= gl_word;
                        gl_cnt     <= gl_cnt + 24'd16;
                        if (!gl_td_phase) begin
                            gl_wr_entry <= 1'b0;
                            gl_word     <= gl_word + 16'd1;
                        end else if (gl_half) begin
                            gl_wr_entry <= 1'b1;
                            gl_half     <= 1'b0;
                            gl_word     <= gl_word + 16'd1;
                        end else begin
                            gl_wr_entry <= 1'b0;
                            gl_lo       <= dma_rd_data;
                            gl_half     <= 1'b1;
                        end
                        if (dma_rd_data_last)
                            gl_state <= GL_LAST;
                    end
                end
                GL_LAST: begin
                    // The write of the final beat commits at this edge
                    if (!gl_td_phase && reg_td_len != 32'd0) begin
                        gl_addr     <= reg_td_addr;
                        gl_len      <= reg_td_len[23:0];
                        gl_td_phase <= 1'b1;
                        gl_half     <= 1'b0;
                        gl_writing  <= 1'b0;
                        gl_wr_entry <= 1'b0;
                        gl_word     <= '0;          // tensor descriptors start at entry 0
                        gl_state    <= GL_CMD;
                    end else begin
                        gl_state <= GL_START;
                    end
                end
                GL_START: begin
                    graph_start_r <= 1'b1;
                    gl_state      <= GL_IDLE;
                end
                default: gl_state <= GL_IDLE;
            endcase
        end
    end
    assign gl_cmd_valid = (gl_state == GL_CMD);
    assign gl_cmd_addr  = gl_addr;
    assign gl_cmd_len   = gl_len;

    // Program SRAM: port B = loader writes, port A = graph_fetch reads
    logic [9:0]   prog_rd_addr;
    logic         prog_rd_en;
    logic [127:0] prog_rd_data;
    // Loader write register stage: the program SRAM and the tensor table
    // inputs come from registers placed next to them (the loader beats are
    // two cycles apart, so the extra cycle costs nothing).  The host only
    // starts the graph after gl_busy clears, which is long after the last
    // write has landed.
    logic        prog_we_q, td_we_q;
    logic [9:0]  prog_addr_q;
    logic [127:0] prog_din_q;
    logic [7:0]  td_addr_q;
    logic [255:0] td_din_q;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            prog_we_q   <= 1'b0;
            prog_addr_q <= '0;
            prog_din_q  <= '0;
            td_we_q     <= 1'b0;
            td_addr_q   <= '0;
            td_din_q    <= '0;
        end else begin
            prog_we_q   <= gl_prog_we;
            prog_addr_q <= gl_waddr[9:0];
            prog_din_q  <= gl_cap;
            td_we_q     <= gl_td_we;
            td_addr_q   <= gl_waddr[7:0];
            td_din_q    <= gl_td_word;
        end
    end
    sram_dp #(.DEPTH(1024), .WIDTH(128)) u_prog_sram (
        .clk    (clk),
        .en_a   (prog_rd_en),
        .we_a   (1'b0),
        .addr_a (prog_rd_addr),
        .din_a  (128'd0),
        .dout_a (prog_rd_data),
        .en_b   (prog_we_q),
        .we_b   (prog_we_q),
        .addr_b (prog_addr_q),
        .din_b  (prog_din_q),
        .dout_b ()
    );

    // Tensor table: 256 entries x 256 bit, three read ports for graph_top
    logic [7:0]   td_rd0_addr, td_rd1_addr, td_rd2_addr;
    logic [255:0] td_rd0_data, td_rd1_data, td_rd2_data;
    tensor_table u_tensor_table (
        .clk      (clk),
        .rst_n    (rst_int_n),
        .wr_en    (td_we_q),
        .wr_addr  (td_addr_q),
        .wr_data  (td_din_q),
        .rd0_addr (td_rd0_addr),
        .rd0_data (td_rd0_data),
        .rd1_addr (td_rd1_addr),
        .rd1_data (td_rd1_data),
        .rd2_addr (td_rd2_addr),
        .rd2_data (td_rd2_data)
    );

    // graph_top
    logic gp_sm_valid, gp_re_valid, gp_me_valid, gp_ga_valid, gp_sl_valid, gp_ct_valid;
    logic [15:0] gp_sm_src_base, gp_sm_dst_base, gp_sm_length;
    logic [15:0] gp_sm_scale_factor, gp_sm_causal_limit, gp_sm_rows;
    logic        gp_sm_causal_mask_en;
    logic [7:0]  gp_sm_dtype;
    logic [7:0]  gp_re_opcode;
    logic [15:0] gp_re_src_base, gp_re_dst_base, gp_re_reduce_dim, gp_re_outer_count;
    logic [7:0]  gp_me_opcode;
    logic [15:0] gp_me_src_base, gp_me_dst_base, gp_me_length;
    logic [7:0]  gp_me_dtype;
    logic [15:0] gp_ga_src_base, gp_ga_idx_base, gp_ga_dst_base, gp_ga_num_indices, gp_ga_row_size, gp_ga_num_rows;
    logic [15:0] gp_sl_src_base, gp_sl_dst_base, gp_sl_src_row_len, gp_sl_dst_row_len, gp_sl_start_offset, gp_sl_num_rows;
    logic [15:0] gp_ct_src0_base, gp_ct_src1_base, gp_ct_dst_base, gp_ct_src0_row_len, gp_ct_src1_row_len, gp_ct_num_rows;
    logic [15:0] gp_ap_src_base, gp_ap_dst_base, gp_ap_c, gp_ap_h, gp_ap_w;
    logic [7:0]  gp_ap_kh, gp_ap_kw, gp_ap_sh, gp_ap_sw;
    logic [15:0] gp_mp_src_base, gp_mp_dst_base, gp_mp_c, gp_mp_h, gp_mp_w;
    logic [7:0]  gp_mp_kh, gp_mp_kw, gp_mp_sh, gp_mp_sw;
    logic [15:0] gp_pd_src_base, gp_pd_dst_base, gp_pd_c, gp_pd_h, gp_pd_w;
    logic [7:0]  gp_pd_top, gp_pd_bottom, gp_pd_left, gp_pd_right;
    logic [15:0] gp_rz_src_base, gp_rz_dst_base, gp_rz_c, gp_rz_in_h, gp_rz_in_w, gp_rz_out_h, gp_rz_out_w;
    logic [15:0] gp_ca_src_base, gp_ca_dst_base, gp_ca_length;
    logic [7:0]  gp_ca_src_dtype, gp_ca_dst_dtype;
    logic gp_ap_valid, gp_mp_valid, gp_pd_valid, gp_rz_valid, gp_ca_valid;
    logic gp_sm_done,  gp_re_done,  gp_me_done,  gp_ga_done,  gp_sl_done,  gp_ct_done;
    logic gp_ap_done,  gp_mp_done,  gp_pd_done,  gp_rz_done,  gp_ca_done;
    logic gp_dma_done;
    logic gp_ew_busy;

    // This build enables the INT8 GEMM datapath only.  With the dtype input
    // left variable, synthesis keeps the complete FP16 MAC/accumulate/store
    // path of the array (+156k LUT, +256 DSP) which is not needed for TNP-005.
    // A graph GEMM whose descriptor dtype is not 0 is rejected: the command
    // is not forwarded and STATUS.error is raised.
    wire  gp_gm_dtype_ok = (gp_gm_dtype == 8'd0);
    logic gp_gm_ack_r;                     // one-cycle done for a rejected command
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            graph_gm_dtype_err <= 1'b0;
            gp_gm_ack_r        <= 1'b0;
        end else begin
            gp_gm_ack_r <= gp_gm_cmd_valid && !gp_gm_dtype_ok;
            if (graph_start_req)
                graph_gm_dtype_err <= 1'b0;
            else if (gp_gm_ack_r)
                graph_gm_dtype_err <= 1'b1;
        end
    end

    // Strided DMA is not supported by the byte-SRAM bridge: acknowledge the
    // command at once and raise STATUS.error instead of stalling the graph.
    logic gp_dma_strided_d;
    logic gp_dma_strided_ack;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            gp_dma_strided_d   <= 1'b0;
            gp_dma_strided_ack <= 1'b0;
            graph_dma_err      <= 1'b0;
        end else begin
            gp_dma_strided_ack <= gp_dma_cmd_valid && gp_dma_strided && !gp_dma_strided_d;
            gp_dma_strided_d   <= gp_dma_cmd_valid && gp_dma_strided;
            if (graph_start_req)
                graph_dma_err <= 1'b0;
            else if (gp_dma_strided_ack)
                graph_dma_err <= 1'b1;
        end
    end
    // Loader reads never reach the dispatcher; the engines' done pulses do
    assign gp_dma_done = gp_dma_strided_ack |
                         ((dma_rd_done & ~rd_to_loader) | dma_wr_done);

    graph_top #(
        .PROG_SRAM_AW (10),
        .SRAM0_AW     (16)
    ) u_graph_top (
        .clk            (clk),
        .rst_n          (rst_int_n),
        .start          (graph_start_r),
        .prog_len       (graph_prog_len),
        .scheduler_mode (reg_exec_mode[1]),
        .prog_rd_en     (prog_rd_en),
        .prog_rd_addr   (prog_rd_addr),
        .prog_rd_data   (prog_rd_data),
        .td_rd0_addr    (td_rd0_addr),
        .td_rd0_data    (td_rd0_data),
        .td_rd1_addr    (td_rd1_addr),
        .td_rd1_data    (td_rd1_data),
        .td_rd2_addr    (td_rd2_addr),
        .td_rd2_data    (td_rd2_data),
        .gm_cmd_valid   (gp_gm_cmd_valid),
        .gm_cmd_src0    (gp_gm_src0),
        .gm_cmd_src1    (gp_gm_src1),
        .gm_cmd_dst     (gp_gm_dst),
        .gm_cmd_M       (gp_gm_m),
        .gm_cmd_N       (gp_gm_n),
        .gm_cmd_K       (gp_gm_k),
        .gm_cmd_flags   (gp_gm_flags),
        .gm_cmd_imm     (gp_gm_imm),
        .gm_cmd_dtype   (gp_gm_dtype),
        .gm_done        (gm_done | gp_gm_ack_r),
        .sm_cmd_valid   (gp_sm_valid),
        .sm_src_base    (gp_sm_src_base),
        .sm_dst_base    (gp_sm_dst_base),
        .sm_length      (gp_sm_length),
        .sm_cmd_dtype   (gp_sm_dtype),
        .sm_scale_factor (gp_sm_scale_factor),
        .sm_causal_mask_en (gp_sm_causal_mask_en),
        .sm_causal_limit (gp_sm_causal_limit),
        .sm_rows         (gp_sm_rows),
        .sm_done        (gp_sm_done),
        .re_cmd_valid   (gp_re_valid),
        .re_cmd_opcode  (gp_re_opcode),
        .re_cmd_src_base(gp_re_src_base),
        .re_cmd_dst_base(gp_re_dst_base),
        .re_cmd_reduce_dim(gp_re_reduce_dim),
        .re_cmd_outer_count(gp_re_outer_count),
        .re_done        (gp_re_done),
        .me_cmd_valid   (gp_me_valid),
        .me_cmd_opcode  (gp_me_opcode),
        .me_cmd_src_base(gp_me_src_base),
        .me_cmd_dst_base(gp_me_dst_base),
        .me_cmd_length  (gp_me_length),
        .me_cmd_dtype   (gp_me_dtype),
        .me_done        (gp_me_done),
        .ga_cmd_valid   (gp_ga_valid),
        .ga_cmd_src_base(gp_ga_src_base),
        .ga_cmd_idx_base(gp_ga_idx_base),
        .ga_cmd_dst_base(gp_ga_dst_base),
        .ga_cmd_num_indices(gp_ga_num_indices),
        .ga_cmd_row_size(gp_ga_row_size),
        .ga_cmd_num_rows(gp_ga_num_rows),
        .ga_done        (gp_ga_done),
        .sl_cmd_valid   (gp_sl_valid),
        .sl_cmd_src_base(gp_sl_src_base),
        .sl_cmd_dst_base(gp_sl_dst_base),
        .sl_cmd_src_row_len(gp_sl_src_row_len),
        .sl_cmd_dst_row_len(gp_sl_dst_row_len),
        .sl_cmd_start_offset(gp_sl_start_offset),
        .sl_cmd_num_rows(gp_sl_num_rows),
        .sl_done        (gp_sl_done),
        .ct_cmd_valid   (gp_ct_valid),
        .ct_cmd_src0_base(gp_ct_src0_base),
        .ct_cmd_src1_base(gp_ct_src1_base),
        .ct_cmd_dst_base(gp_ct_dst_base),
        .ct_cmd_src0_row_len(gp_ct_src0_row_len),
        .ct_cmd_src1_row_len(gp_ct_src1_row_len),
        .ct_cmd_num_rows(gp_ct_num_rows),
        .ct_done        (gp_ct_done),
        .ap_cmd_valid   (gp_ap_valid),
        .ap_cmd_src_base(gp_ap_src_base),
        .ap_cmd_dst_base(gp_ap_dst_base),
        .ap_cmd_C       (gp_ap_c),
        .ap_cmd_H       (gp_ap_h),
        .ap_cmd_W       (gp_ap_w),
        .ap_cmd_kh      (gp_ap_kh),
        .ap_cmd_kw      (gp_ap_kw),
        .ap_cmd_sh      (gp_ap_sh),
        .ap_cmd_sw      (gp_ap_sw),
        .ap_done        (gp_ap_done),
        .mp_cmd_valid   (gp_mp_valid),
        .mp_cmd_src_base(gp_mp_src_base),
        .mp_cmd_dst_base(gp_mp_dst_base),
        .mp_cmd_C       (gp_mp_c),
        .mp_cmd_H       (gp_mp_h),
        .mp_cmd_W       (gp_mp_w),
        .mp_cmd_kh      (gp_mp_kh),
        .mp_cmd_kw      (gp_mp_kw),
        .mp_cmd_sh      (gp_mp_sh),
        .mp_cmd_sw      (gp_mp_sw),
        .mp_done        (gp_mp_done),
        .pd_cmd_valid   (gp_pd_valid),
        .pd_cmd_src_base(gp_pd_src_base),
        .pd_cmd_dst_base(gp_pd_dst_base),
        .pd_cmd_C       (gp_pd_c),
        .pd_cmd_H       (gp_pd_h),
        .pd_cmd_W       (gp_pd_w),
        .pd_cmd_pad_top (gp_pd_top),
        .pd_cmd_pad_bottom(gp_pd_bottom),
        .pd_cmd_pad_left(gp_pd_left),
        .pd_cmd_pad_right(gp_pd_right),
        .pd_done        (gp_pd_done),
        .rz_cmd_valid   (gp_rz_valid),
        .rz_cmd_src_base(gp_rz_src_base),
        .rz_cmd_dst_base(gp_rz_dst_base),
        .rz_cmd_C       (gp_rz_c),
        .rz_cmd_in_H    (gp_rz_in_h),
        .rz_cmd_in_W    (gp_rz_in_w),
        .rz_cmd_out_H   (gp_rz_out_h),
        .rz_cmd_out_W   (gp_rz_out_w),
        .rz_done        (gp_rz_done),
        .ca_cmd_valid   (gp_ca_valid),
        .ca_cmd_src_base(gp_ca_src_base),
        .ca_cmd_dst_base(gp_ca_dst_base),
        .ca_cmd_length  (gp_ca_length),
        .ca_cmd_src_dtype(gp_ca_src_dtype),
        .ca_cmd_dst_dtype(gp_ca_dst_dtype),
        .ca_done        (gp_ca_done),
        .dma_cmd_valid  (gp_dma_cmd_valid),
        .dma_ddr_addr   (gp_dma_ddr_addr),
        .dma_sram_addr  (gp_dma_sram_addr),
        .dma_length     (gp_dma_length),
        .dma_direction  (gp_dma_direction),
        .dma_strided    (gp_dma_strided),
        .dma_stride     (gp_dma_stride),
        .dma_count      (gp_dma_count),
        .dma_block_len  (gp_dma_block_len),
        .dma_done       (gp_dma_done),
        .ew_rd_en       (gp_ew_rd_en),
        .ew_rd_addr     (gp_ew_rd_addr),
        .ew_rd_data     (gp_ew_rd_data),
        .ew_wr_en       (gp_ew_wr_en),
        .ew_wr_addr     (gp_ew_wr_addr),
        .ew_wr_data     (gp_ew_wr_data),
        .ew_busy        (gp_ew_busy),
        .perf_total_cycles(perf_total), .perf_gemm_cycles(perf_gemm), .perf_softmax_cycles(perf_softmax),
        .perf_dma_cycles(perf_dma), .perf_reduce_cycles(perf_reduce), .perf_math_cycles(perf_math),
        .perf_gather_cycles(perf_gather), .perf_slice_cycles(perf_slice), .perf_concat_cycles(perf_concat),
        .perf_avgpool_cycles(perf_avgpool), .perf_ew_cycles(perf_ew), .perf_overlap_cycles(perf_overlap),
        .perf_stall_cycles(perf_stall),
        .graph_done     (graph_done),
        .graph_busy     (graph_busy),
        .graph_status   (graph_status_w),
        .graph_pc       (graph_pc_w),
        .graph_last_op  (graph_last_op_w)
    );

    // Engines that are not implemented in this build: acknowledge each graph
    // command after a few cycles so the dispatcher keeps advancing.
    // ---- Graph operator engines (shared byte SRAM) -------------------------
    // The engines share the internal reset through a fanout-limited copy so
    // the soft-reset net does not become a high-fanout timing path.
    (* max_fanout = 64 *) wire rst_eng = rst_int_n;
    // Command fields come straight from graph_top.  Every engine uses the
    // 1-cycle read latency of the data SRAM; writes go through the SRAM write
    // register stage (one cycle after sram_wr_en).  The serial dispatcher
    // runs one op at a time, so only one engine is ever active.

    softmax_engine u_softmax (
        .clk             (clk),
        .rst_n           (rst_eng),
        // graph mode: dispatcher command; legacy (ucode) mode: OP_SOFTMAX
        // with scale = imm (0 means 1.0), causal limit = K, one row, INT8
        .cmd_valid       (graph_mode ? gp_sm_valid : softmax_cmd_valid),
        .cmd_ready       (),
        .length          (graph_mode ? gp_sm_length   : softmax_cmd_len),
        .src_base        (graph_mode ? gp_sm_src_base : softmax_cmd_src0),
        .dst_base        (graph_mode ? gp_sm_dst_base : softmax_cmd_dst),
        .scale_factor    (graph_mode ? gp_sm_scale_factor : 16'd256),   // legacy softmax: imm is ignored, scale = 1.0
        .causal_mask_en  (graph_mode ? gp_sm_causal_mask_en : softmax_cmd_flags[4]),
        .causal_limit    (graph_mode ? gp_sm_causal_limit : decoded_instr.K),
        .rows            (graph_mode ? gp_sm_rows : 16'd1),
        .cmd_dtype       (graph_mode ? gp_sm_dtype[1:0] : 2'd0),
        .sram_rd_en      (sm_rd_en),
        .sram_rd_addr    (sm_rd_addr),
        .sram_rd_data    (gemm_sram_dout),
        .sram_wr_en      (sm_wr_en),
        .sram_wr_addr    (sm_wr_addr),
        .sram_wr_data    (sm_wr_data),
        .scratch_wr_en   (sm_scr_wr_en),
        .scratch_wr_addr (sm_scr_wr_addr),
        .scratch_wr_data (sm_scr_wr_data),
        .scratch_rd_en   (sm_scr_rd_en),
        .scratch_rd_addr (sm_scr_rd_addr),
        .scratch_rd_data (sm_scr_rd_data),
        .busy            (sm_busy),
        .done            (gp_sm_done)
    );
    // Softmax scratch: 16-bit x 4096 (row maxima, sums, exp sums)
    sram_dp #(.DEPTH(4096), .WIDTH(16)) u_softmax_scratch (
        .clk    (clk),
        .en_a   (sm_scr_rd_en),
        .we_a   (1'b0),
        .addr_a (sm_scr_rd_addr[11:0]),
        .din_a  (16'd0),
        .dout_a (sm_scr_rd_data),
        .en_b   (sm_scr_wr_en),
        .we_b   (sm_scr_wr_en),
        .addr_b (sm_scr_wr_addr[11:0]),
        .din_b  (sm_scr_wr_data),
        .dout_b ()
    );


    reduce_engine #(.SRAM0_AW(16)) u_re (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_re_valid),
        .cmd_opcode     (gp_re_opcode[7:0]),
        .cmd_src_base   (gp_re_src_base),
        .cmd_dst_base   (gp_re_dst_base),
        .cmd_reduce_dim (gp_re_reduce_dim),
        .cmd_outer_count(gp_re_outer_count),
        .sram_rd_en     (re_rd_en),
        .sram_rd_addr   (re_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (re_wr_en),
        .sram_wr_addr   (re_wr_addr),
        .sram_wr_data   (re_wr_data),
        .busy           (),
        .done           (gp_re_done)
    );


    math_engine #(.SRAM0_AW(16)) u_me (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_me_valid),
        .cmd_opcode     (gp_me_opcode[7:0]),
        .cmd_src_base   (gp_me_src_base),
        .cmd_dst_base   (gp_me_dst_base),
        .cmd_length     (gp_me_length),
        .cmd_dtype      (gp_me_dtype[1:0]),
        .sram_rd_en     (me_rd_en),
        .sram_rd_addr   (me_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (me_wr_en),
        .sram_wr_addr   (me_wr_addr),
        .sram_wr_data   (me_wr_data),
        .busy           (),
        .done           (gp_me_done)
    );


    gather_engine #(.SRAM0_AW(16)) u_ga (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_ga_valid),
        .cmd_src_base   (gp_ga_src_base),
        .cmd_idx_base   (gp_ga_idx_base),
        .cmd_dst_base   (gp_ga_dst_base),
        .cmd_num_indices(gp_ga_num_indices),
        .cmd_row_size   (gp_ga_row_size),
        .cmd_num_rows   (gp_ga_num_rows),
        .sram_rd_en     (ga_rd_en),
        .sram_rd_addr   (ga_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (ga_wr_en),
        .sram_wr_addr   (ga_wr_addr),
        .sram_wr_data   (ga_wr_data),
        .busy           (),
        .done           (gp_ga_done)
    );


    slice_engine #(.SRAM0_AW(16)) u_sl (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_sl_valid),
        .cmd_src_base   (gp_sl_src_base),
        .cmd_dst_base   (gp_sl_dst_base),
        .cmd_src_row_len(gp_sl_src_row_len),
        .cmd_dst_row_len(gp_sl_dst_row_len),
        .cmd_start_offset(gp_sl_start_offset),
        .cmd_num_rows   (gp_sl_num_rows),
        .sram_rd_en     (sl_rd_en),
        .sram_rd_addr   (sl_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (sl_wr_en),
        .sram_wr_addr   (sl_wr_addr),
        .sram_wr_data   (sl_wr_data),
        .busy           (),
        .done           (gp_sl_done)
    );


    concat_engine #(.SRAM0_AW(16)) u_ct (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_ct_valid),
        .cmd_src0_base  (gp_ct_src0_base),
        .cmd_src1_base  (gp_ct_src1_base),
        .cmd_dst_base   (gp_ct_dst_base),
        .cmd_src0_row_len(gp_ct_src0_row_len),
        .cmd_src1_row_len(gp_ct_src1_row_len),
        .cmd_num_rows   (gp_ct_num_rows),
        .sram_rd_en     (ct_rd_en),
        .sram_rd_addr   (ct_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (ct_wr_en),
        .sram_wr_addr   (ct_wr_addr),
        .sram_wr_data   (ct_wr_data),
        .busy           (),
        .done           (gp_ct_done)
    );


    avgpool2d_engine #(.SRAM0_AW(16)) u_ap (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_ap_valid),
        .cmd_src_base   (gp_ap_src_base),
        .cmd_dst_base   (gp_ap_dst_base),
        .cmd_C          (gp_ap_c),
        .cmd_H          (gp_ap_h),
        .cmd_W          (gp_ap_w),
        .cmd_kh         (gp_ap_kh),
        .cmd_kw         (gp_ap_kw),
        .cmd_sh         (gp_ap_sh),
        .cmd_sw         (gp_ap_sw),
        .sram_rd_en     (ap_rd_en),
        .sram_rd_addr   (ap_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (ap_wr_en),
        .sram_wr_addr   (ap_wr_addr),
        .sram_wr_data   (ap_wr_data),
        .busy           (),
        .done           (gp_ap_done)
    );


    maxpool2d_engine #(.SRAM0_AW(16)) u_mp (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_mp_valid),
        .cmd_src_base   (gp_mp_src_base),
        .cmd_dst_base   (gp_mp_dst_base),
        .cmd_C          (gp_mp_c),
        .cmd_H          (gp_mp_h),
        .cmd_W          (gp_mp_w),
        .cmd_kh         (gp_mp_kh),
        .cmd_kw         (gp_mp_kw),
        .cmd_sh         (gp_mp_sh),
        .cmd_sw         (gp_mp_sw),
        .sram_rd_en     (mp_rd_en),
        .sram_rd_addr   (mp_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (mp_wr_en),
        .sram_wr_addr   (mp_wr_addr),
        .sram_wr_data   (mp_wr_data),
        .busy           (),
        .done           (gp_mp_done)
    );


    pad_engine #(.SRAM0_AW(16)) u_pd (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_pd_valid),
        .cmd_src_base   (gp_pd_src_base),
        .cmd_dst_base   (gp_pd_dst_base),
        .cmd_C          (gp_pd_c),
        .cmd_H          (gp_pd_h),
        .cmd_W          (gp_pd_w),
        .cmd_pad_top    (gp_pd_top),
        .cmd_pad_bottom (gp_pd_bottom),
        .cmd_pad_left   (gp_pd_left),
        .cmd_pad_right  (gp_pd_right),
        .sram_rd_en     (pd_rd_en),
        .sram_rd_addr   (pd_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (pd_wr_en),
        .sram_wr_addr   (pd_wr_addr),
        .sram_wr_data   (pd_wr_data),
        .busy           (),
        .done           (gp_pd_done)
    );


    resize_nearest_engine #(.SRAM0_AW(16)) u_rz (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_rz_valid),
        .cmd_src_base   (gp_rz_src_base),
        .cmd_dst_base   (gp_rz_dst_base),
        .cmd_C          (gp_rz_c),
        .cmd_in_H       (gp_rz_in_h),
        .cmd_in_W       (gp_rz_in_w),
        .cmd_out_H      (gp_rz_out_h),
        .cmd_out_W      (gp_rz_out_w),
        .sram_rd_en     (rz_rd_en),
        .sram_rd_addr   (rz_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (rz_wr_en),
        .sram_wr_addr   (rz_wr_addr),
        .sram_wr_data   (rz_wr_data),
        .busy           (),
        .done           (gp_rz_done)
    );


    cast_engine #(.SRAM0_AW(16)) u_ca (
        .clk            (clk),
        .rst_n          (rst_eng),
        .cmd_valid      (gp_ca_valid),
        .cmd_src_base   (gp_ca_src_base),
        .cmd_dst_base   (gp_ca_dst_base),
        .cmd_length     (gp_ca_length),
        .cmd_src_dtype  (gp_ca_src_dtype[7:0]),
        .cmd_dst_dtype  (gp_ca_dst_dtype[7:0]),
        .sram_rd_en     (ca_rd_en),
        .sram_rd_addr   (ca_rd_addr),
        .sram_rd_data   (gemm_sram_dout),
        .sram_wr_en     (ca_wr_en),
        .sram_wr_addr   (ca_wr_addr),
        .sram_wr_data   (ca_wr_data),
        .busy           (),
        .done           (gp_ca_done)
    );

    // =========================================================================
    // =========================================================================
    // Legacy (ucode) LLM engines, TNP-016 phase 1: softmax (shared with the
    // graph dispatcher, see u_softmax), layernorm, GELU/SiLU and vec.
    // Their SRAM port outputs are registered inside the engines (t52 style);
    // the ports are merged into the shared SRAM0 ports with OR trees below.
    // =========================================================================
    assign softmax_done    = gp_sm_done;      // u_softmax.done (graph or legacy command)
    assign layernorm_done  = ln_done;
    assign gelu_done       = ge_done;
    assign vec_done        = ve_done;
    assign rmsnorm_done    = rn_done;
    assign rope_done       = rp_done;

    rmsnorm_engine u_rmsnorm (
        .clk           (clk),
        .rst_n         (rst_eng),
        .cmd_valid     (rmsnorm_cmd_valid),
        .cmd_ready     (),
        .length        (rmsnorm_cmd_len),
        .src_base      (rmsnorm_cmd_src0),      // SRAM0
        .dst_base      (rmsnorm_cmd_dst),       // SRAM0
        .gamma_base    (rmsnorm_cmd_gamma),     // SRAM1 (src1 of the instruction)
        .sram_rd0_en   (rn_rd0_en),
        .sram_rd0_addr (rn_rd0_addr),
        .sram_rd0_data (gemm_sram_dout),
        .sram_rd1_en   (rn_rd1_en),
        .sram_rd1_addr (rn_rd1_addr),
        .sram_rd1_data (rn_rd1_data),
        .sram_wr_en    (rn_wr_en),
        .sram_wr_addr  (rn_wr_addr),
        .sram_wr_data  (rn_wr_data),
        .busy          (rn_busy),
        .done          (rn_done)
    );

    rope_engine u_rope (
        .clk           (clk),
        .rst_n         (rst_eng),
        .cmd_valid     (rope_cmd_valid),
        .cmd_ready     (),
        .src_base      (rope_cmd_src0),         // SRAM0: Q or K [num_rows, head_dim]
        .dst_base      (rope_cmd_dst),          // SRAM0
        .num_rows      (rope_cmd_num_rows),
        .head_dim      (rope_cmd_head_dim),
        .pos_offset    (rope_cmd_pos_offset),
        .sin_base      (rope_cmd_sin_base),     // SRAM1
        .cos_base      (rope_cmd_cos_base),     // SRAM1
        .sram_rd0_en   (rp_rd0_en),
        .sram_rd0_addr (rp_rd0_addr),
        .sram_rd0_data (gemm_sram_dout),
        .sram_rd1_en   (rp_rd1_en),
        .sram_rd1_addr (rp_rd1_addr),
        .sram_rd1_data (rp_rd1_data),
        .sram_wr_en    (rp_wr_en),
        .sram_wr_addr  (rp_wr_addr),
        .sram_wr_data  (rp_wr_data),
        .busy          (rp_busy),
        .done          (rp_done)
    );

    layernorm_engine u_layernorm (
        .clk           (clk),
        .rst_n         (rst_eng),
        .cmd_valid     (layernorm_cmd_valid),
        .cmd_ready     (),
        .length        (layernorm_cmd_len),
        .src_base      (layernorm_cmd_src0),
        .dst_base      (layernorm_cmd_dst),
        .gamma_base    (16'd0),                   // INT8 path uses unity gamma (engine)
        .beta_base     (decoded_instr.src1_base), // beta in SRAM1 (rd1)
        .cmd_dtype     (2'd0),
        .sram_rd0_en   (ln_rd0_en),
        .sram_rd0_addr (ln_rd0_addr),
        .sram_rd0_data (gemm_sram_dout),
        .sram_rd1_en   (ln_rd1_en),
        .sram_rd1_addr (ln_rd1_addr),
        .sram_rd1_data (ln_rd1_data),
        .sram_wr_en    (ln_wr_en),
        .sram_wr_addr  (ln_wr_addr),
        .sram_wr_data  (ln_wr_data),
        .busy          (ln_busy),
        .done          (ln_done)
    );

    gelu_engine u_gelu (
        .clk         (clk),
        .rst_n       (rst_eng),
        .cmd_valid   (gelu_cmd_valid),
        .cmd_ready   (),
        .length      (gelu_cmd_len),
        .src_base    (gelu_cmd_src0),
        .dst_base    (gelu_cmd_dst),
        .silu_mode   (silu_mode),
        .sram_rd_en  (ge_rd_en),
        .sram_rd_addr(ge_rd_addr),
        .sram_rd_data(gemm_sram_dout),
        .sram_wr_en  (ge_wr_en),
        .sram_wr_addr(ge_wr_addr),
        .sram_wr_data(ge_wr_data),
        .busy        (ge_busy),
        .done        (ge_done)
    );

    vec_engine u_vec (
        .clk         (clk),
        .rst_n       (rst_eng),
        .cmd_valid   (vec_cmd_valid),
        .cmd_ready   (),
        .opcode      (vec_cmd_flags[1:0]),
        .length      (vec_cmd_len),
        .src0_base   (vec_cmd_src0),
        .src1_base   (vec_cmd_src1),
        .dst_base    (vec_cmd_dst),
        .scale       (vec_cmd_imm[7:0]),
        .shift       (vec_cmd_imm[15:8]),
        .copy2d_mode (vec_cmd_flags[2]),
        .cmd_M       (decoded_instr.M),
        .cmd_K       (decoded_instr.K),
        .cmd_imm     (decoded_instr.imm),
        .sram_rd0_en  (ve_rd0_en),
        .sram_rd0_addr(ve_rd0_addr),
        .sram_rd0_data(gemm_sram_dout),
        .sram_rd1_en  (ve_rd1_en),
        .sram_rd1_addr(ve_rd1_addr),
        .sram_rd1_data(ve_rd1_data),
        .sram_wr_en   (ve_wr_en),
        .sram_wr_addr (ve_wr_addr),
        .sram_wr_data (ve_wr_data),
        .busy         (ve_busy),
        .done         (ve_done)
    );

    // ------------------------------------------------------------------
    // KV cache (TNP-018 phase 2b): kv_ctrl reads the K / V vector from SRAM0
    // (append) or writes the cached vectors back to SRAM0 (read); the
    // physical cache sits behind the kv_cache_backend seam (on-chip BRAM now,
    // HBM / DDR4 later).  KV commands are issued to the DMA engine slot, so
    // the SRAM-user mutex already excludes every other SRAM0 user.
    // ------------------------------------------------------------------
    localparam int KV_MAX_LAYERS = 4, KV_MAX_HEADS = 4, KV_MAX_SEQ = 512, KV_HEAD_DIM = 16, KV_DW = 8;
    kv_ctrl #(
        .MAX_LAYERS (KV_MAX_LAYERS),
        .MAX_HEADS  (KV_MAX_HEADS),
        .MAX_SEQ    (KV_MAX_SEQ),
        .HEAD_DIM   (KV_HEAD_DIM),
        .DW         (KV_DW)
    ) u_kv_ctrl (
        .clk             (clk),
        .rst_n           (rst_eng),
        .cmd_valid       (kv_cmd_valid),
        .cmd_opcode      (kv_cmd_opcode),
        .cmd_src0        (kv_cmd_src0),
        .cmd_dst         (kv_cmd_dst),
        .cmd_m           (decoded_instr.M),        // layer
        .cmd_n           (decoded_instr.N),        // vector length (HEAD_DIM)
        .cmd_k           (decoded_instr.K),        // time index (append) / time count (read)
        .cmd_flags       (kv_cmd_flags),           // bit 0: 0 = K, 1 = V
        .cmd_imm         (kv_cmd_imm),             // head
        .sram_rd_en      (kv_rd_en),
        .sram_rd_addr    (kv_rd_addr),
        .sram_rd_data    (gemm_sram_dout),
        .sram_wr_en      (kv_wr_en),
        .sram_wr_addr    (kv_wr_addr),
        .sram_wr_data    (kv_wr_data),
        .append_valid    (kv_append_valid),
        .append_ready    (kv_append_ready),
        .append_layer    (kv_append_layer),
        .append_head     (kv_append_head),
        .append_time     (kv_append_time),
        .append_is_v     (kv_append_is_v),
        .append_data     (kv_append_data),
        .append_done     (kv_append_done),
        .read_req_valid  (kv_read_req_valid),
        .read_req_ready  (kv_read_req_ready),
        .read_layer      (kv_read_layer),
        .read_head       (kv_read_head),
        .read_time_start (kv_read_time_start),
        .read_time_len   (kv_read_time_len),
        .read_is_v       (kv_read_is_v),
        .read_data_valid (kv_read_data_valid),
        .read_data       (kv_read_data),
        .read_data_last  (kv_read_data_last),
        .busy            (kv_busy),
        .done            (kv_done)
    );

    kv_cache_backend #(
        .MAX_LAYERS (KV_MAX_LAYERS),
        .MAX_HEADS  (KV_MAX_HEADS),
        .MAX_SEQ    (KV_MAX_SEQ),
        .HEAD_DIM   (KV_HEAD_DIM),
        .DW         (KV_DW)
    ) u_kv_backend (
        .clk             (clk),
        .rst_n           (rst_eng),
        .append_valid    (kv_append_valid),
        .append_ready    (kv_append_ready),
        .append_layer    (kv_append_layer),
        .append_head     (kv_append_head),
        .append_time     (kv_append_time),
        .append_is_v     (kv_append_is_v),
        .append_data     (kv_append_data),
        .append_done     (kv_append_done),
        .read_req_valid  (kv_read_req_valid),
        .read_req_ready  (kv_read_req_ready),
        .read_layer      (kv_read_layer),
        .read_head       (kv_read_head),
        .read_time_start (kv_read_time_start),
        .read_time_len   (kv_read_time_len),
        .read_is_v       (kv_read_is_v),
        .read_data_valid (kv_read_data_valid),
        .read_data       (kv_read_data),
        .read_data_last  (kv_read_data_last)
    );

    // ------------------------------------------------------------------
    // SRAM1: 32 KB x 8 parameter memory (beta / gamma / second operands /
    // RoPE tables in a later phase).  Port A is read by layernorm.rd1 and
    // vec.rd1 (only one legacy engine is active at a time); port B is
    // written by a legacy DMA_LOAD with flags[7] = 1 (HBM -> SRAM1) or by
    // the SRAM0 -> SRAM1 copy FSM (flags[7] = 1 and flags[2:0] = 7).
    // ------------------------------------------------------------------
    // SRAM1 read port: layernorm.rd1, vec.rd1, rmsnorm.rd1 (gamma) or rope.rd1
    // (sin / cos); the SRAM-user rule allows only one of them to be busy.
    wire        sram1_rd_en   = ln_busy ? ln_rd1_en : ve_busy ? ve_rd1_en : rn_busy ? rn_rd1_en : (rp_busy ? rp_rd1_en : 1'b0);
    wire [15:0] sram1_rd_addr = ln_busy ? ln_rd1_addr : ve_busy ? ve_rd1_addr : rn_busy ? rn_rd1_addr : rp_rd1_addr;
    wire        sram1_din_sel_cp;
    wire [15:0] sram1_wr_addr_nx;
    wire [7:0]  sram1_wr_data_nx;
    wire        sram1_wr_en_nx = (dma_ld_wr_req & dma_ld_to_sram1) | dma_cp_wr_en;
    assign sram1_din_sel_cp  = dma_cp_wr_en;
    assign sram1_wr_addr_nx  = sram1_din_sel_cp ? dma_cp_addr : dma_ld_wr_addr;
    assign sram1_wr_data_nx  = sram1_din_sel_cp ? gemm_sram_dout : dma_ld_wr_data;
    logic       sram1_we_q;
    logic [14:0] sram1_addr_q;
    logic [7:0] sram1_din_q;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            sram1_we_q   <= 1'b0;
            sram1_addr_q <= '0;
            sram1_din_q  <= '0;
        end else begin
            sram1_we_q   <= sram1_wr_en_nx;
            sram1_addr_q <= sram1_wr_addr_nx[14:0];
            sram1_din_q  <= sram1_wr_data_nx;
        end
    end
    logic [7:0] sram1_dout;
    sram_dp #(.DEPTH(32768), .WIDTH(8)) u_sram1 (
        .clk    (clk),
        .en_a   (sram1_rd_en),
        .we_a   (1'b0),
        .addr_a (sram1_rd_addr[14:0]),
        .din_a  (8'd0),
        .dout_a (sram1_dout),
        .en_b   (sram1_we_q),
        .we_b   (sram1_we_q),
        .addr_b (sram1_addr_q),
        .din_b  (sram1_din_q),
        .dout_b ()
    );
    assign ln_rd1_data = sram1_dout;
    assign ve_rd1_data = sram1_dout;
    assign rn_rd1_data = sram1_dout;
    assign rp_rd1_data = sram1_dout;

    // ------------------------------------------------------------------
    // SRAM0 -> SRAM1 copy FSM (legacy DMA_LOAD with flags[7] = 1 and
    // flags[2:0] = 3'b111; no AXI transaction).  src0 = SRAM0 byte address,
    // dst = SRAM1 byte address, N = byte count.  Three cycles per byte: the
    // read is issued in CP_READ (registered, on SRAM0 in CP_DATA, byte valid
    // in CP_WRITE), the byte is written to SRAM1 from CP_WRITE (registered,
    // on the SRAM in the next cycle).  Completion pulses dma_cp_done into
    // engine_done_vec[5].
    // ------------------------------------------------------------------
    typedef enum logic [1:0] {CP_IDLE, CP_READ, CP_DATA, CP_WRITE} cp_state_t;
    cp_state_t  cp_state;
    logic [15:0] cp_src, cp_dst, cp_cnt, cp_len;
    assign dma_cp_active = (cp_state != CP_IDLE);
    assign dma_cp_wr_en  = (cp_state == CP_WRITE);
    assign dma_cp_addr   = cp_dst + cp_cnt;
    always_ff @(posedge clk or negedge rst_int_n) begin
        if (!rst_int_n) begin
            cp_state       <= CP_IDLE;
            dma_cp_rd_en_q <= 1'b0;
            dma_cp_rd_addr_q <= '0;
            dma_cp_done    <= 1'b0;
            cp_src <= '0; cp_dst <= '0; cp_cnt <= '0; cp_len <= '0;
        end else begin
            dma_cp_done    <= 1'b0;
            dma_cp_rd_en_q <= 1'b0;
            case (cp_state)
                CP_IDLE: if (legacy_dma_cp) begin
                    cp_src <= dec_dma_rd_src;
                    cp_dst <= dec_dma_rd_dst;
                    cp_cnt <= 16'd0;
                    cp_len <= dec_dma_rd_len;
                    cp_state <= (dec_dma_rd_len == 16'd0) ? CP_IDLE : CP_READ;
                    if (dec_dma_rd_len == 16'd0) dma_cp_done <= 1'b1;
                end
                CP_READ: begin
                    dma_cp_rd_en_q   <= 1'b1;              // request on SRAM0 in CP_DATA
                    dma_cp_rd_addr_q <= cp_src + cp_cnt;
                    cp_state <= CP_DATA;
                end
                CP_DATA:
                    cp_state <= CP_WRITE;                 // SRAM0 byte valid in CP_WRITE
                CP_WRITE: begin
                    // the byte is in gemm_sram_dout now; the SRAM1 write registers latch it
                    if (cp_cnt == cp_len - 16'd1) begin
                        cp_state    <= CP_IDLE;
                        dma_cp_done <= 1'b1;
                    end else begin
                        cp_cnt   <= cp_cnt + 16'd1;
                        cp_state <= CP_READ;
                    end
                end
                default: cp_state <= CP_IDLE;
            endcase
        end
    end

    // =========================================================================
    // Simulation-only assertions
    // =========================================================================
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (rst_int_n && issue_valid) begin
            assert (issue_engine_id < NUM_ENGINES)   // 8 engines: compare at full width
                else $error("Invalid engine ID: %0d", issue_engine_id);
        end
    end
`endif

endmodule

`default_nettype wire
