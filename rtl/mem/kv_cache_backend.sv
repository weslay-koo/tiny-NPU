// =============================================================================
// kv_cache_backend.sv - KV cache backend for the U280 legacy (ucode) path
//
// This is the single seam between the KV controller (rtl/ctrl/kv_ctrl.sv) and
// the physical cache.  kv_ctrl talks to this module only through the two
// request/acknowledge handshakes below; the module currently wraps the
// on-chip block-RAM cache (rtl/mem/kv_cache_bank.sv).
//
// Append handshake (one vector per request):
//   append_valid / append_ready   request / accept (same cycle = accepted)
//   append_layer / append_head / append_time / append_is_v
//   append_data                   HEAD_DIM * DW bits
//   append_done                   pulsed when the vector is stored
// Read handshake (one vector per request):
//   read_req_valid / read_req_ready
//   read_layer / read_head / read_time_start / read_time_len / read_is_v
//   read_data_valid / read_data / read_data_last   response stream
//
// Capacity of the on-chip implementation (default parameters):
//   2 (K and V) * MAX_LAYERS * MAX_HEADS * MAX_SEQ * HEAD_DIM * DW bytes
//   = 2 * 4 * 4 * 512 * 16 * 8 = 262,144 bytes = 256 KB (about 57 RAMB36).
//
// Future backends (HBM-resident hot cache, DDR4 cold cache) replace the
// instance inside this module and must keep both handshakes: a request is
// accepted when valid && ready, the response may take arbitrarily long, and
// read_data_last marks the final vector of a multi-position read.  Nothing
// outside this module may depend on the BRAM implementation.
// =============================================================================
`timescale 1ns/1ps

module kv_cache_backend #(
    parameter int MAX_LAYERS = 4,
    parameter int MAX_HEADS  = 4,
    parameter int MAX_SEQ    = 512,
    parameter int HEAD_DIM   = 16,
    parameter int DW         = 8
) (
    input  wire                          clk,
    input  wire                          rst_n,
    // append (write one vector)
    input  wire                          append_valid,
    output logic                         append_ready,
    input  wire  [$clog2(MAX_LAYERS)-1:0] append_layer,
    input  wire  [$clog2(MAX_HEADS)-1:0]  append_head,
    input  wire  [$clog2(MAX_SEQ)-1:0]    append_time,
    input  wire                          append_is_v,
    input  wire  [HEAD_DIM*DW-1:0]       append_data,
    output logic                         append_done,
    // read (stream of vectors)
    input  wire                          read_req_valid,
    output logic                         read_req_ready,
    input  wire  [$clog2(MAX_LAYERS)-1:0] read_layer,
    input  wire  [$clog2(MAX_HEADS)-1:0]  read_head,
    input  wire  [$clog2(MAX_SEQ)-1:0]    read_time_start,
    input  wire  [$clog2(MAX_SEQ)-1:0]    read_time_len,
    input  wire                          read_is_v,
    output logic                         read_data_valid,
    output logic [HEAD_DIM*DW-1:0]       read_data,
    output logic                         read_data_last
);

    // On-chip block-RAM cache (phase 2b).  A later backend replaces only
    // this instance.
    kv_cache_bank #(
        .MAX_LAYERS (MAX_LAYERS),
        .MAX_HEADS  (MAX_HEADS),
        .MAX_SEQ    (MAX_SEQ),
        .HEAD_DIM   (HEAD_DIM),
        .DW         (DW)
    ) u_bank (
        .clk             (clk),
        .rst_n           (rst_n),
        .append_valid    (append_valid),
        .append_ready    (append_ready),
        .append_layer    (append_layer),
        .append_head     (append_head),
        .append_time     (append_time),
        .append_is_v     (append_is_v),
        .append_data     (append_data),
        .append_done     (append_done),
        .read_req_valid  (read_req_valid),
        .read_req_ready  (read_req_ready),
        .read_layer      (read_layer),
        .read_head       (read_head),
        .read_time_start (read_time_start),
        .read_time_len   (read_time_len),
        .read_is_v       (read_is_v),
        .read_data_valid (read_data_valid),
        .read_data       (read_data),
        .read_data_last  (read_data_last)
    );

endmodule
