// =============================================================================
//  krnl_gemm.v -- TNP-003 minimal GEMM closed loop on Alveo U280
//
//  Host view (user_managed, xrt::ip raw registers):
//    0x00 ID      RO  0x47454D30 ("GEM0")
//    0x04 CTRL    RW  bit0 = start (self-clearing)
//    0x08 STATUS  RO  bit0 busy, bit1 done, bit2 err
//    0x0C A_LO / 0x10 A_HI   A matrix HBM address
//    0x14 B_LO / 0x18 B_HI   B matrix HBM address
//    0x1C C_LO / 0x20 C_HI   C matrix HBM address
//    0x24 M, 0x28 N, 0x2C K  (each <= 16)
//    0x30 STATE   RO  datapath FSM state
//    0x34 RUNS    RO
//
//  Layout (INT8 row-major): A[M][K], B[K][N], C[M][N] as int32 values.
//  m_axi_gmem is 128-bit data / 64-bit address; Vitis inserts width adapters.
// =============================================================================
`default_nettype none

module krnl_gemm #(
    parameter integer C_S_AXI_CONTROL_DATA_WIDTH = 32,
    parameter integer C_S_AXI_CONTROL_ADDR_WIDTH = 12,
    parameter integer C_M_AXI_GMEM_ID_WIDTH      = 4,
    parameter integer C_M_AXI_GMEM_ADDR_WIDTH    = 64,
    parameter integer C_M_AXI_GMEM_DATA_WIDTH    = 128
) (
    input  wire ap_clk,
    input  wire ap_rst_n,

    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_awaddr,
    input  wire                                    s_axi_control_awvalid,
    output wire                                    s_axi_control_awready,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_wdata,
    input  wire [C_S_AXI_CONTROL_DATA_WIDTH/8-1:0] s_axi_control_wstrb,
    input  wire                                    s_axi_control_wvalid,
    output wire                                    s_axi_control_wready,
    output wire [1:0]                              s_axi_control_bresp,
    output wire                                    s_axi_control_bvalid,
    input  wire                                    s_axi_control_bready,
    input  wire [C_S_AXI_CONTROL_ADDR_WIDTH-1:0]   s_axi_control_araddr,
    input  wire                                    s_axi_control_arvalid,
    output wire                                    s_axi_control_arready,
    output wire [C_S_AXI_CONTROL_DATA_WIDTH-1:0]   s_axi_control_rdata,
    output wire [1:0]                              s_axi_control_rresp,
    output wire                                    s_axi_control_rvalid,
    input  wire                                    s_axi_control_rready,

    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_awid,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]      m_axi_gmem_awaddr,
    output wire [7:0]                              m_axi_gmem_awlen,
    output wire [2:0]                              m_axi_gmem_awsize,
    output wire [1:0]                              m_axi_gmem_awburst,
    output wire                                    m_axi_gmem_awvalid,
    input  wire                                    m_axi_gmem_awready,
    output wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]      m_axi_gmem_wdata,
    output wire [C_M_AXI_GMEM_DATA_WIDTH/8-1:0]    m_axi_gmem_wstrb,
    output wire                                    m_axi_gmem_wlast,
    output wire                                    m_axi_gmem_wvalid,
    input  wire                                    m_axi_gmem_wready,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_bid,
    input  wire [1:0]                              m_axi_gmem_bresp,
    input  wire                                    m_axi_gmem_bvalid,
    output wire                                    m_axi_gmem_bready,

    output wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_arid,
    output wire [C_M_AXI_GMEM_ADDR_WIDTH-1:0]      m_axi_gmem_araddr,
    output wire [7:0]                              m_axi_gmem_arlen,
    output wire [2:0]                              m_axi_gmem_arsize,
    output wire [1:0]                              m_axi_gmem_arburst,
    output wire                                    m_axi_gmem_arvalid,
    input  wire                                    m_axi_gmem_arready,
    input  wire [C_M_AXI_GMEM_ID_WIDTH-1:0]        m_axi_gmem_rid,
    input  wire [C_M_AXI_GMEM_DATA_WIDTH-1:0]      m_axi_gmem_rdata,
    input  wire [1:0]                              m_axi_gmem_rresp,
    input  wire                                    m_axi_gmem_rlast,
    input  wire                                    m_axi_gmem_rvalid,
    output wire                                    m_axi_gmem_rready
);

    localparam [31:0] ID_VALUE = 32'h4745_4D30;   // "GEM0"
    localparam [2:0]  AXI_SIZE = $clog2(C_M_AXI_GMEM_DATA_WIDTH/8);

    localparam [3:0]
        S_IDLE    = 4'd0,
        S_LD_AR   = 4'd1,
        S_LD_DATA = 4'd2,
        S_LD_WR   = 4'd3,
        S_GEMM_P  = 4'd4,
        S_GEMM_W  = 4'd5,
        S_C_COPY  = 4'd6,
        S_WR_AW   = 4'd7,
        S_WR_W    = 4'd8,
        S_WR_B    = 4'd9,
        S_FILL    = 4'd10,
        S_DONE    = 4'd11;

    // ------------------------------------------------------------------
    // All module-level signals (declared before use)
    // ------------------------------------------------------------------
    reg [31:0] reg_ctrl, reg_a_lo, reg_a_hi, reg_b_lo, reg_b_hi;
    reg [31:0] reg_c_lo, reg_c_hi, reg_m, reg_n, reg_k;
    reg [31:0] reg_dbg_base;
    reg [31:0] reg_runs;
    reg [31:0] rdb_cnt;
    reg        busy_r, done_r, err_r;

    wire [31:0] status_w = {29'd0, err_r, done_r, busy_r};

    reg        aw_got, w_got;
    reg [31:0] awaddr_r, wdata_r;
    reg [3:0]  wstrb_r;
    reg        bvalid_r;
    reg [1:0]  bresp_r;

    reg        ar_got;
    reg [31:0] araddr_r;
    reg        rvalid_r;
    reg [31:0] rdata_r;

    // datapath
    reg [3:0]  state;
    reg        ld_b;
    reg [31:0] ld_addr, ld_len, ld_base, ld_beat;
    reg [3:0]  ld_byte;
    reg [127:0] ld_buf;
    reg [31:0] c_idx;
    reg [31:0] acc_lat;
    reg        acc_lat_valid;
    reg [31:0] wr_beat;

    // DMA command signals
    reg         rd_cmd_valid;
    wire        rd_cmd_ready;
    wire [31:0] rd_araddr;
    reg [31:0]  rd_cmd_addr;
    reg [23:0]  rd_cmd_len;
    wire        rd_data_valid, rd_data_last;
    wire [127:0] rd_data;
    wire        rd_busy, rd_done;

    reg          wr_cmd_valid;
    wire         wr_cmd_ready;
    wire [31:0]  wr_awaddr;
    reg [31:0]   wr_cmd_addr;
    reg [23:0]   wr_cmd_len;
    wire         wr_data_ready;
    wire         wr_busy, wr_done;

    reg          wr_data_valid;
    reg [511:0]  wr_data_in;
    reg [31:0]  c_reg [0:255];
    // W data is preloaded one beat ahead into a register so the 256:1 c_reg
    // mux does not feed the AXI interconnect directly.
    reg [127:0] wdata_axi_r;
    reg          wr_data_last;

    wire        gm_rd_en, gm_wr_en;
    wire [9:0]  gm_rd_addr, gm_wr_addr;
    wire [7:0]  gm_wr_data;
    wire [7:0]  ab_dout;

    wire        gm_acc_rd_en, acc_wr_en;
    wire [7:0]  gm_acc_rd_addr, acc_wr_addr;
    wire signed [31:0] acc_rd_data, acc_wr_data;

    wire        gm_busy, gm_done;
    wire        sa_clear, sa_en;
    wire signed [7:0]  sa_a_col [16];
    wire signed [7:0]  sa_b_row [16];
    wire signed [31:0] sa_acc [16][16];

    reg         gemm_cmd_valid;

    // SRAM write mux (loader bytes vs gemm store)
    // S_FILL: addresses 0..256 are written for c_idx = 0..256; the extra cycle
    // (c_idx == 257) is a drain cycle for the registered write port below, so
    // the last fill write lands before S_C_COPY issues its first read.
    wire        sram_we   = (state == S_LD_WR) ? 1'b1
                          : (state == S_FILL)  ? (c_idx <= 32'd256)
                          : gm_wr_en;
    wire [9:0]  sram_addr = (state == S_LD_WR) ? (ld_base[9:0] + (ld_beat[9:0] << 4) + {6'b0, ld_byte})
                          : (state == S_FILL)  ? c_idx[9:0]
                          : gm_wr_addr;
    wire [7:0]  sram_din  = (state == S_LD_WR) ? ld_buf[{ld_byte, 3'b000} +: 8]
                          : (state == S_FILL)  ? {1'b0, c_idx[6:0]}
                          : gm_wr_data;

    // The byte SRAM write port is registered: we/addr/din are delayed by
    // exactly one cycle, so every write still happens exactly once and the
    // BRAM write pins are driven by flops only.  No reader touches a written
    // address in the cycle right after a write: S_LD_WR / S_FILL are followed
    // several cycles later by S_C_COPY, and the last gemm_ctrl store write
    // lands while gemm_ctrl is already in ST_TILE_NEXT (before gm_done).
    reg        sram_we_q;
    reg [9:0]  sram_addr_q;
    reg [7:0]  sram_din_q;

    // Debug probes: capture the first GEMM-store write that actually reached
    // the byte SRAM.  hw_emu produces a correct C region while silicon shows a
    // uniform 2-byte offset, so this records the store address/data pair the
    // hardware really used.  Exposed at 0x40/0x44/0x48.
    reg        dbg_st_hit;
    reg [9:0]  dbg_st_addr;
    reg [7:0]  dbg_st_din;
    reg [9:0]  dbg_pre_addr;   // sram_addr one cycle before the register stage
    wire [15:0] gm_dbg_c_base; // gemm_ctrl tile base readback

    // ACC read mux (FSM copy vs gemm)
    wire [7:0]  acc_addr_mux = gm_acc_rd_addr;
    wire        acc_en_mux   = gm_acc_rd_en;

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------
    function automatic [31:0] rd_word(input [31:0] addr);
        case (addr[7:0])
            8'h00:   rd_word = ID_VALUE;
            8'h04:   rd_word = reg_ctrl;
            8'h08:   rd_word = status_w;
            8'h0C:   rd_word = reg_a_lo;
            8'h10:   rd_word = reg_a_hi;
            8'h14:   rd_word = reg_b_lo;
            8'h18:   rd_word = reg_b_hi;
            8'h1C:   rd_word = reg_c_lo;
            8'h20:   rd_word = reg_c_hi;
            8'h24:   rd_word = reg_m;
            8'h28:   rd_word = reg_n;
            8'h2C:   rd_word = reg_k;
            8'h30:   rd_word = {28'd0, state};
            8'h34:   rd_word = reg_runs;
            8'h38:   rd_word = reg_dbg_base;
            8'h3C:   rd_word = rdb_cnt;
            8'h40:   rd_word = {22'd0, dbg_st_addr};
            8'h44:   rd_word = {24'd0, dbg_st_din};
            8'h48:   rd_word = {31'd0, dbg_st_hit};
            8'h4C:   rd_word = {16'd0, gm_dbg_c_base};
            8'h50:   rd_word = {22'd0, dbg_pre_addr};
            default: rd_word = 32'h0000_0000;
        endcase
    endfunction

    wire [31:0] c_elems = reg_m * reg_n;
    wire [3:0]  st_mask = (reg_ctrl[4:1] == 4'd0) ? 4'b1111 : reg_ctrl[4:1];

    // ------------------------------------------------------------------
    // AXI-Lite slave
    // ------------------------------------------------------------------
    assign s_axi_control_awready = ~aw_got & ~bvalid_r;
    assign s_axi_control_wready  = ~w_got  & ~bvalid_r;
    assign s_axi_control_bvalid  = bvalid_r;
    assign s_axi_control_bresp   = bresp_r;
    wire wr_hit = aw_got & w_got & ~bvalid_r;
    wire [31:0] wmask = {{8{wstrb_r[3]}}, {8{wstrb_r[2]}}, {8{wstrb_r[1]}}, {8{wstrb_r[0]}}};

    assign s_axi_control_arready = ~ar_got & ~rvalid_r;
    assign s_axi_control_rvalid  = rvalid_r;
    assign s_axi_control_rdata   = rdata_r;
    assign s_axi_control_rresp   = 2'b00;

    // ------------------------------------------------------------------
    // Sub-modules
    // ------------------------------------------------------------------
    wire        ab_rd_en   = (state == S_C_COPY) ? 1'b1 : gm_rd_en;
    wire [9:0]  ab_rd_addr = (state == S_C_COPY) ? (reg_dbg_base[9:0] + c_idx[9:0]) : gm_rd_addr;

    sram_dp #(.DEPTH(1024), .WIDTH(8)) u_ab_sram (
        .clk    (ap_clk),
        .en_a   (ab_rd_en),
        .we_a   (1'b0),
        .addr_a (ab_rd_addr),
        .din_a  (8'd0),
        .dout_a (ab_dout),
        .en_b   (sram_we_q),
        .we_b   (sram_we_q),
        .addr_b (sram_addr_q),
        .din_b  (sram_din_q),
        .dout_b ()
    );

    sram_dp #(.DEPTH(256), .WIDTH(32)) u_acc_sram (
        .clk    (ap_clk),
        .en_a   (acc_en_mux),
        .we_a   (1'b0),
        .addr_a (acc_addr_mux),
        .din_a  (32'd0),
        .dout_a (acc_rd_data),
        .en_b   (acc_wr_en),
        .we_b   (acc_wr_en),
        .addr_b (acc_wr_addr),
        .din_b  (acc_wr_data),
        .dout_b ()
    );

    gemm_ctrl #(
        .ARRAY_M     (16),
        .ARRAY_N     (16),
        .DATA_W      (8),
        .ACC_W       (32),
        .SRAM_ADDR_W (10)
    ) u_gemm_ctrl (
        .clk          (ap_clk),
        .rst_n        (ap_rst_n),
        .cmd_valid    (gemm_cmd_valid),
        .cmd_src0     (16'd0),
        .cmd_src1     (16'd256),
        .cmd_dst      (16'd512),
        .cmd_M        (reg_m[15:0]),
        .cmd_N        (reg_n[15:0]),
        .cmd_K        (reg_k[15:0]),
        .cmd_flags    (8'd0),
        .cmd_imm      (16'd0),
        .cmd_dtype    (1'b0),
        .sram_rd_en   (gm_rd_en),
        .sram_rd_addr (gm_rd_addr),
        .sram_rd_data (ab_dout),
        .sram_wr_en   (gm_wr_en),
        .sram_wr_addr (gm_wr_addr),
        .sram_wr_data (gm_wr_data),
        .acc_rd_en    (gm_acc_rd_en),
        .acc_rd_addr  (gm_acc_rd_addr),
        .acc_rd_data  (acc_rd_data),
        .acc_wr_en    (acc_wr_en),
        .acc_wr_addr  (acc_wr_addr),
        .acc_wr_data  (acc_wr_data),
        .sa_clear     (sa_clear),
        .sa_en        (sa_en),
        .sa_a_col     (sa_a_col),
        .sa_b_row     (sa_b_row),
        .sa_acc       (sa_acc),
        .dtype_fp16   (sa_dtype_fp16),
        .sa_a_col_fp16(sa_a_col_fp16),
        .sa_b_row_fp16(sa_b_row_fp16),
        .busy         (gm_busy),
        .done         (gm_done),
        .dbg_c_base   (gm_dbg_c_base)
    );

    wire        sa_dtype_fp16;
    wire signed [15:0] sa_a_col_fp16 [16];
    wire signed [15:0] sa_b_row_fp16 [16];

    systolic_array #(.M(16), .N(16), .DATA_W(8), .ACC_W(32)) u_systolic (
        .clk          (ap_clk),
        .rst_n        (ap_rst_n),
        .clear_acc    (sa_clear),
        .en           (sa_en),
        .dtype_fp16   (sa_dtype_fp16),
        .a_col        (sa_a_col),
        .b_row        (sa_b_row),
        .a_col_fp16   (sa_a_col_fp16),
        .b_row_fp16   (sa_b_row_fp16),
        .acc_out      (sa_acc),
        .acc_valid    ()
    );

    // ------------------------------------------------------------------
    // Custom AXI4 read FSM (single burst per matrix; A/B are <= 256 B here)
    // ------------------------------------------------------------------
    localparam [1:0] R_IDLE = 2'd0, R_AR = 2'd1, R_DATA = 2'd2, R_DONE = 2'd3;
    reg [1:0]  rstate;
    wire [31:0] rd_beats_m1 = (ld_len >> 4) - 32'd1;

    assign m_axi_gmem_araddr  = {32'd0, ld_addr};
    assign m_axi_gmem_arid    = {C_M_AXI_GMEM_ID_WIDTH{1'b0}};
    assign m_axi_gmem_arlen   = rd_beats_m1[7:0];
    assign m_axi_gmem_arsize  = AXI_SIZE;
    assign m_axi_gmem_arburst = 2'b01;
    assign m_axi_gmem_arvalid = (rstate == R_AR);
    // only accept an R beat while we are ready to consume it (not during
    // the 64-cycle SRAM write of the previous beat)
    assign m_axi_gmem_rready  = (state == S_LD_DATA) && (rstate == R_DATA);

    reg [511:0] rd_beat_data;
    reg         rd_beat_last;


    // Custom AXI4 write FSM (same shape as the TNP-001 smoke kernel, which
    // was validated in hw_emu and on the board).
    reg [31:0] wbeat;
    // Registered at start so AWLEN/WLAST come from flops, not from a live
    // multiply feeding the HBM interconnect (that was the post-route critical
    // path: DSP -> SmartConnect -> HBM pipeline CE).
    reg [31:0] wr_nbeats_r, wr_last_r;
    wire [31:0] wr_nbeats = wr_nbeats_r;
    wire [31:0] wr_last   = wr_last_r;

    assign m_axi_gmem_awaddr  = {32'd0, reg_c_lo};
    assign m_axi_gmem_awid    = {C_M_AXI_GMEM_ID_WIDTH{1'b0}};
    assign m_axi_gmem_awlen   = wr_last[7:0];
    assign m_axi_gmem_awsize  = AXI_SIZE;
    assign m_axi_gmem_awburst = 2'b01;
    assign m_axi_gmem_awvalid = (state == S_WR_AW);
    assign m_axi_gmem_wdata   = wdata_axi_r;
    assign m_axi_gmem_wstrb   = {(C_M_AXI_GMEM_DATA_WIDTH/8){1'b1}};
    assign m_axi_gmem_wlast   = (wbeat == wr_last);
    assign m_axi_gmem_wvalid  = (state == S_WR_W);
    assign m_axi_gmem_bready  = 1'b1;

    // ------------------------------------------------------------------
    // Main sequential
    // ------------------------------------------------------------------
    always @(posedge ap_clk) begin
        if (!ap_rst_n) begin
            aw_got <= 1'b0; w_got <= 1'b0; bvalid_r <= 1'b0; bresp_r <= 2'b0;
            awaddr_r <= 32'd0; wdata_r <= 32'd0; wstrb_r <= 4'd0;
            ar_got <= 1'b0; araddr_r <= 32'd0; rvalid_r <= 1'b0; rdata_r <= 32'd0;
            reg_ctrl <= 0; reg_a_lo <= 0; reg_a_hi <= 0; reg_b_lo <= 0; reg_b_hi <= 0;
            reg_c_lo <= 0; reg_c_hi <= 0; reg_m <= 0; reg_n <= 0; reg_k <= 0;
            reg_dbg_base <= 32'd512;
            rdb_cnt <= 32'd0;
            reg_runs <= 0; busy_r <= 1'b0; done_r <= 1'b0; err_r <= 1'b0;
            wdata_axi_r <= 128'd0; wr_nbeats_r <= 32'd0; wr_last_r <= 32'd0;
            sram_we_q <= 1'b0; sram_addr_q <= 10'd0; sram_din_q <= 8'd0;
            dbg_st_hit <= 1'b0; dbg_st_addr <= 10'd0; dbg_st_din <= 8'd0;
            dbg_pre_addr <= 10'd0;
            state <= S_IDLE;
            ld_b <= 1'b0; ld_addr <= 0; ld_len <= 0; ld_base <= 0;
            ld_beat <= 0; ld_byte <= 0; ld_buf <= 0;
            c_idx <= 0; acc_lat <= 0; acc_lat_valid <= 1'b0; wr_beat <= 0;
            rstate <= R_IDLE; rd_beat_last <= 1'b0;
            wr_cmd_valid <= 0; wr_cmd_addr <= 0; wr_cmd_len <= 0;
            wr_data_valid <= 0; wr_data_in <= 0; wr_data_last <= 0;
            gemm_cmd_valid <= 0;
        end else begin
            // ---------------- byte SRAM write pipeline ----------------
            sram_we_q   <= sram_we;
            sram_addr_q <= sram_addr;
            sram_din_q  <= sram_din;

            // First store write that lands in the byte SRAM (post-register)
            if (!dbg_st_hit && sram_we_q && (state == S_GEMM_W)) begin
                dbg_st_hit  <= 1'b1;
                dbg_st_addr <= sram_addr_q;
                dbg_st_din  <= sram_din_q;
            end
            // Same write, one cycle earlier (combinational mux output)
            if (!dbg_st_hit && sram_we && (state == S_GEMM_W))
                dbg_pre_addr <= sram_addr;

            // ---------------- AXI-Lite write ----------------
            if (s_axi_control_awvalid && s_axi_control_awready) begin
                aw_got <= 1'b1; awaddr_r <= s_axi_control_awaddr;
            end
            if (s_axi_control_wvalid && s_axi_control_wready) begin
                w_got <= 1'b1; wdata_r <= s_axi_control_wdata; wstrb_r <= s_axi_control_wstrb;
            end
            if (wr_hit) begin
                case (awaddr_r[7:0])
                    8'h04: reg_ctrl <= (reg_ctrl & ~wmask) | (wdata_r & wmask);
                    8'h0C: reg_a_lo <= (reg_a_lo & ~wmask) | (wdata_r & wmask);
                    8'h10: reg_a_hi <= (reg_a_hi & ~wmask) | (wdata_r & wmask);
                    8'h14: reg_b_lo <= (reg_b_lo & ~wmask) | (wdata_r & wmask);
                    8'h18: reg_b_hi <= (reg_b_hi & ~wmask) | (wdata_r & wmask);
                    8'h1C: reg_c_lo <= (reg_c_lo & ~wmask) | (wdata_r & wmask);
                    8'h20: reg_c_hi <= (reg_c_hi & ~wmask) | (wdata_r & wmask);
                    8'h24: reg_m    <= (reg_m    & ~wmask) | (wdata_r & wmask);
                    8'h28: reg_n    <= (reg_n    & ~wmask) | (wdata_r & wmask);
                    8'h2C: reg_k    <= (reg_k    & ~wmask) | (wdata_r & wmask);
                    8'h38: reg_dbg_base <= (reg_dbg_base & ~wmask) | (wdata_r & wmask);
                    default: ;
                endcase
                aw_got <= 1'b0; w_got <= 1'b0; bvalid_r <= 1'b1; bresp_r <= 2'b00;
            end
            if (bvalid_r && s_axi_control_bready) bvalid_r <= 1'b0;

            // ---------------- AXI-Lite read ----------------
            if (s_axi_control_arvalid && s_axi_control_arready) begin
                ar_got <= 1'b1; araddr_r <= s_axi_control_araddr;
            end
            if (ar_got && !rvalid_r) begin
                ar_got <= 1'b0; rvalid_r <= 1'b1; rdata_r <= rd_word(araddr_r);
            end
            if (rvalid_r && s_axi_control_rready) rvalid_r <= 1'b0;

            // ---------------- datapath FSM ----------------
            gemm_cmd_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (reg_ctrl[0]) begin
                        reg_ctrl <= reg_ctrl & ~32'h1;
                        busy_r <= 1'b1; done_r <= 1'b0; err_r <= 1'b0;
                        wr_nbeats_r <= (reg_m * reg_n) >> 2;
                        wr_last_r   <= ((reg_m * reg_n) >> 2) - 32'd1;
                        ld_beat <= 32'd0;
                        c_idx   <= 32'd0;
                        if (reg_ctrl[6]) begin
                            c_idx <= 32'd0;
                            state <= S_FILL;
                        end else if (st_mask[0]) begin
                            ld_b <= 1'b0; ld_addr <= reg_a_lo;
                            ld_len <= reg_m * reg_k; ld_base <= 32'd0;
                            state <= S_LD_AR;
                        end else if (st_mask[1]) begin
                            ld_b <= 1'b1; ld_addr <= reg_b_lo;
                            ld_len <= reg_k * reg_n; ld_base <= 32'd256;
                            state <= S_LD_AR;
                        end else if (st_mask[2]) begin
                            state <= S_GEMM_P;
                        end else if (st_mask[3]) begin
                            state <= S_C_COPY;
                        end else begin
                            state <= S_DONE;
                        end
                    end
                end

                S_LD_AR: begin
                    case (rstate)
                        R_IDLE: rstate <= R_AR;
                        R_AR: if (m_axi_gmem_arready) begin
                                  rstate <= R_DATA;
                                  state  <= S_LD_DATA;
                              end
                        default: rstate <= R_IDLE;   // re-arm for the next matrix
                    endcase
                end

                S_LD_DATA: begin
                    if (rstate == R_DATA && m_axi_gmem_rvalid) begin
                        ld_buf       <= reg_ctrl[7] ? {64{8'hA5}} : m_axi_gmem_rdata;
                        rdb_cnt      <= rdb_cnt + 32'd1;
                        rd_beat_last <= m_axi_gmem_rlast;
                        ld_byte      <= 6'd0;
                        state        <= S_LD_WR;
                    end
                end

                S_LD_WR: begin
                    if (ld_byte != 4'd15) begin
                        ld_byte <= ld_byte + 4'd1;
                    end else begin
                        if (rd_beat_last) begin
                            if (!ld_b) begin
                                if (st_mask[1]) begin
                                    ld_b    <= 1'b1;
                                    ld_addr <= reg_b_lo;
                                    ld_len  <= reg_k * reg_n;
                                    ld_base <= 32'd256;
                                    ld_beat <= 32'd0;
                                    state   <= S_LD_AR;
                                end else if (st_mask[2]) begin
                                    state <= S_GEMM_P;
                                end else if (st_mask[3]) begin
                                    state <= S_C_COPY;
                                end else begin
                                    state <= S_DONE;
                                end
                            end else begin
                                if (st_mask[2]) state <= S_GEMM_P;
                                else if (st_mask[3]) state <= S_C_COPY;
                                else state <= S_DONE;
                            end
                        end else begin
                            ld_beat <= ld_beat + 32'd1;
                            state   <= S_LD_DATA;
                        end
                    end
                end

                S_GEMM_P: begin
                    gemm_cmd_valid <= 1'b1;
                    state <= S_GEMM_W;
                end

                S_GEMM_W: begin
                    if (sa_en && c_idx <= 32'd3) begin
                        c_idx <= c_idx + 32'd1;
                    end
                    if (gm_wr_en && c_idx <= 32'd3) begin
                        c_idx <= c_idx + 32'd1;
                    end
                    if (gm_done) begin
                        if (st_mask[3]) begin
                            c_idx <= 32'd0;
                            state <= S_C_COPY;
                        end else begin
                            state <= S_DONE;
                        end
                    end
                end

                // Debug: fill SRAM[0..256] with 0..127 pattern, then copy it back out.
                // c_idx == 257 is the drain cycle of the registered write port.
                S_FILL: begin
                    if (c_idx <= 32'd256) begin
                        c_idx <= c_idx + 32'd1;
                    end else begin
                        c_idx <= 32'd0;
                        state <= S_C_COPY;
                    end
                end

                // gemm_ctrl writes the requantized INT8 result to the byte
                // SRAM at 0x200 (single-K-tile path).  Copy 256 bytes into a
                // register file, sign-extended to int32, for the DMA write.
                S_C_COPY: begin
                    if (c_idx < 32'd256) begin
                        if (c_idx > 32'd0)
                            c_reg[c_idx - 32'd1] <= reg_ctrl[5]
                                ? (c_idx - 32'd1)
                                : {{24{ab_dout[7]}}, ab_dout};
                        c_idx <= c_idx + 32'd1;
                    end else begin
                        c_reg[255] <= reg_ctrl[5]
                            ? 32'd255
                            : {{24{ab_dout[7]}}, ab_dout};
                        wbeat <= 32'd0;
                        state <= S_WR_AW;
                    end
                end

                S_WR_AW: begin
                    if (m_axi_gmem_awready) begin
                        wbeat   <= 32'd0;
                        wdata_axi_r <= {c_reg[3], c_reg[2], c_reg[1], c_reg[0]};
                        state   <= S_WR_W;
                    end
                end

                S_WR_W: begin
                    if (m_axi_gmem_wready) begin
                        if (wbeat == wr_last) begin
                            state <= S_WR_B;
                        end else begin
                            wbeat   <= wbeat + 32'd1;
                            wdata_axi_r <= {c_reg[4*(wbeat + 32'd1) + 3], c_reg[4*(wbeat + 32'd1) + 2],
                                            c_reg[4*(wbeat + 32'd1) + 1], c_reg[4*(wbeat + 32'd1) + 0]};
                        end
                    end
                end

                S_WR_B: begin
                    if (m_axi_gmem_bvalid) state <= S_DONE;
                end

                S_DONE: begin
                    busy_r <= 1'b0; done_r <= 1'b1;
                    reg_runs <= reg_runs + 32'd1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule

`default_nettype wire
