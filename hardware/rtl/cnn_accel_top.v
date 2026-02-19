//============================================================================
// Module: cnn_accel_top - CNN Accelerator Top Level
// Project: CNN Accelerator for PYNQ Z2 (Zynq-7020)
// Description: Top-level module integrating conv PE, line buffer, activation,
//              and pooling with AXI-Stream data interfaces and AXI-Lite control.
//              Processes one CNN layer at a time under PS control.
//============================================================================

module cnn_accel_top #(
    parameter DATA_WIDTH    = 8,
    parameter ACC_WIDTH     = 32,
    parameter AXI_DATA_W    = 32,    // AXI-Stream data width
    parameter AXI_LITE_AW   = 6,     // AXI-Lite address width (64 bytes)
    parameter AXI_LITE_DW   = 32,    // AXI-Lite data width
    parameter MAX_IMG_WIDTH = 416,
    parameter NUM_PE        = 1,     // Number of parallel PEs (for multi-channel)
    parameter WEIGHT_BUF_DEPTH = 1024 // Weight buffer depth in words
)(
    input  wire                        clk,
    input  wire                        rst_n,
    
    // =====================================================================
    // AXI4-Lite Slave Interface (Control Registers from PS)
    // =====================================================================
    input  wire [AXI_LITE_AW-1:0]      s_axi_lite_awaddr,
    input  wire                        s_axi_lite_awvalid,
    output wire                        s_axi_lite_awready,
    input  wire [AXI_LITE_DW-1:0]      s_axi_lite_wdata,
    input  wire [AXI_LITE_DW/8-1:0]    s_axi_lite_wstrb,
    input  wire                        s_axi_lite_wvalid,
    output wire                        s_axi_lite_wready,
    output wire [1:0]                  s_axi_lite_bresp,
    output wire                        s_axi_lite_bvalid,
    input  wire                        s_axi_lite_bready,
    input  wire [AXI_LITE_AW-1:0]      s_axi_lite_araddr,
    input  wire                        s_axi_lite_arvalid,
    output wire                        s_axi_lite_arready,
    output wire [AXI_LITE_DW-1:0]      s_axi_lite_rdata,
    output wire [1:0]                  s_axi_lite_rresp,
    output wire                        s_axi_lite_rvalid,
    input  wire                        s_axi_lite_rready,
    
    // =====================================================================
    // AXI4-Stream Slave Interface (Input Data from DMA)
    // =====================================================================
    input  wire [AXI_DATA_W-1:0]       s_axis_tdata,
    input  wire                        s_axis_tvalid,
    output wire                        s_axis_tready,
    input  wire                        s_axis_tlast,
    input  wire [AXI_DATA_W/8-1:0]     s_axis_tkeep,
    
    // =====================================================================
    // AXI4-Stream Master Interface (Output Data to DMA)
    // =====================================================================
    output wire [AXI_DATA_W-1:0]       m_axis_tdata,
    output wire                        m_axis_tvalid,
    input  wire                        m_axis_tready,
    output wire                        m_axis_tlast,
    output wire [AXI_DATA_W/8-1:0]     m_axis_tkeep,
    
    // Interrupt to PS
    output wire                        o_interrupt
);

    // =====================================================================
    // Control Registers (AXI-Lite mapped)
    // =====================================================================
    // 0x00: CTRL      - bit[0]=start, bit[1]=load_weights_mode
    // 0x04: STATUS    - bit[0]=idle, bit[1]=done
    // 0x08: IMG_W     - Input width
    // 0x0C: IMG_H     - Input height
    // 0x10: IN_CH     - Input channels (for current tile)
    // 0x14: OUT_CH    - Output channels (for current tile)
    // 0x18: STRIDE    - Convolution stride (1 or 2)
    // 0x1C: POOL_EN   - Enable pooling
    // 0x20: ACT_MODE  - 0=none, 1=ReLU, 2=LeakyReLU
    // 0x24: SHIFT     - Requantization right-shift amount
    // 0x28: NUM_PIXELS - Total input pixels for this layer
    
    reg [AXI_LITE_DW-1:0] reg_ctrl;
    reg [AXI_LITE_DW-1:0] reg_status;
    reg [AXI_LITE_DW-1:0] reg_img_w;
    reg [AXI_LITE_DW-1:0] reg_img_h;
    reg [AXI_LITE_DW-1:0] reg_in_ch;
    reg [AXI_LITE_DW-1:0] reg_out_ch;
    reg [AXI_LITE_DW-1:0] reg_stride;
    reg [AXI_LITE_DW-1:0] reg_pool_en;
    reg [AXI_LITE_DW-1:0] reg_act_mode;
    reg [AXI_LITE_DW-1:0] reg_shift;
    reg [AXI_LITE_DW-1:0] reg_num_pixels;
    
    // Derived control signals
    wire start_pulse    = reg_ctrl[0];
    wire load_wt_mode   = reg_ctrl[1];
    wire [15:0] img_w   = reg_img_w[15:0];
    wire [15:0] img_h   = reg_img_h[15:0];
    wire pool_en        = reg_pool_en[0];
    wire [1:0] act_mode = reg_act_mode[1:0];
    wire [7:0] shift_amt = reg_shift[7:0];
    
    // =====================================================================
    // AXI-Lite Slave Logic
    // =====================================================================
    reg axi_lite_awready_r, axi_lite_wready_r;
    reg axi_lite_bvalid_r;
    reg axi_lite_arready_r, axi_lite_rvalid_r;
    reg [AXI_LITE_DW-1:0] axi_lite_rdata_r;
    reg [AXI_LITE_AW-1:0] axi_write_addr, axi_read_addr;
    
    assign s_axi_lite_awready = axi_lite_awready_r;
    assign s_axi_lite_wready  = axi_lite_wready_r;
    assign s_axi_lite_bresp   = 2'b00;
    assign s_axi_lite_bvalid  = axi_lite_bvalid_r;
    assign s_axi_lite_arready = axi_lite_arready_r;
    assign s_axi_lite_rdata   = axi_lite_rdata_r;
    assign s_axi_lite_rresp   = 2'b00;
    assign s_axi_lite_rvalid  = axi_lite_rvalid_r;
    
    // Write address handshake
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            axi_lite_awready_r <= 1'b0;
            axi_write_addr     <= 0;
        end else if (~axi_lite_awready_r && s_axi_lite_awvalid && s_axi_lite_wvalid) begin
            axi_lite_awready_r <= 1'b1;
            axi_write_addr     <= s_axi_lite_awaddr;
        end else begin
            axi_lite_awready_r <= 1'b0;
        end
    end
    
    // Write data handshake
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            axi_lite_wready_r <= 1'b0;
        else if (~axi_lite_wready_r && s_axi_lite_awvalid && s_axi_lite_wvalid)
            axi_lite_wready_r <= 1'b1;
        else
            axi_lite_wready_r <= 1'b0;
    end
    
    // Write response
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            axi_lite_bvalid_r <= 1'b0;
        else if (axi_lite_awready_r && s_axi_lite_awvalid && axi_lite_wready_r && s_axi_lite_wvalid && ~axi_lite_bvalid_r)
            axi_lite_bvalid_r <= 1'b1;
        else if (s_axi_lite_bready && axi_lite_bvalid_r)
            axi_lite_bvalid_r <= 1'b0;
    end
    
    // Register write logic (active-high clear on CTRL after start)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_ctrl       <= 0;
            reg_img_w      <= 32'd416;
            reg_img_h      <= 32'd416;
            reg_in_ch      <= 32'd3;
            reg_out_ch     <= 32'd16;
            reg_stride     <= 32'd1;
            reg_pool_en    <= 32'd0;
            reg_act_mode   <= 32'd1;
            reg_shift      <= 32'd8;
            reg_num_pixels <= 32'd0;
        end else if (axi_lite_awready_r && s_axi_lite_awvalid && axi_lite_wready_r && s_axi_lite_wvalid) begin
            case (axi_write_addr[5:2])
                4'h0: reg_ctrl       <= s_axi_lite_wdata;
                4'h2: reg_img_w      <= s_axi_lite_wdata;
                4'h3: reg_img_h      <= s_axi_lite_wdata;
                4'h4: reg_in_ch      <= s_axi_lite_wdata;
                4'h5: reg_out_ch     <= s_axi_lite_wdata;
                4'h6: reg_stride     <= s_axi_lite_wdata;
                4'h7: reg_pool_en    <= s_axi_lite_wdata;
                4'h8: reg_act_mode   <= s_axi_lite_wdata;
                4'h9: reg_shift      <= s_axi_lite_wdata;
                4'hA: reg_num_pixels <= s_axi_lite_wdata;
                default: ;
            endcase
        end
    end
    
    // Read address handshake
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            axi_lite_arready_r <= 1'b0;
            axi_read_addr      <= 0;
        end else if (~axi_lite_arready_r && s_axi_lite_arvalid) begin
            axi_lite_arready_r <= 1'b1;
            axi_read_addr      <= s_axi_lite_araddr;
        end else begin
            axi_lite_arready_r <= 1'b0;
        end
    end
    
    // Read data
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            axi_lite_rvalid_r <= 1'b0;
            axi_lite_rdata_r  <= 0;
        end else if (axi_lite_arready_r && s_axi_lite_arvalid && ~axi_lite_rvalid_r) begin
            axi_lite_rvalid_r <= 1'b1;
            case (axi_read_addr[5:2])
                4'h0: axi_lite_rdata_r <= reg_ctrl;
                4'h1: axi_lite_rdata_r <= reg_status;
                4'h2: axi_lite_rdata_r <= reg_img_w;
                4'h3: axi_lite_rdata_r <= reg_img_h;
                4'h4: axi_lite_rdata_r <= reg_in_ch;
                4'h5: axi_lite_rdata_r <= reg_out_ch;
                4'h6: axi_lite_rdata_r <= reg_stride;
                4'h7: axi_lite_rdata_r <= reg_pool_en;
                4'h8: axi_lite_rdata_r <= reg_act_mode;
                4'h9: axi_lite_rdata_r <= reg_shift;
                4'hA: axi_lite_rdata_r <= reg_num_pixels;
                default: axi_lite_rdata_r <= 32'hDEADBEEF;
            endcase
        end else if (axi_lite_rvalid_r && s_axi_lite_rready) begin
            axi_lite_rvalid_r <= 1'b0;
        end
    end

    // =====================================================================
    // Main FSM
    // =====================================================================
    localparam FSM_IDLE         = 3'd0;
    localparam FSM_LOAD_WEIGHTS = 3'd1;
    localparam FSM_PROCESS      = 3'd2;
    localparam FSM_DONE         = 3'd3;
    
    reg [2:0] state, state_next;
    reg [31:0] pixel_counter;
    reg [31:0] output_counter;
    reg        done_flag;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= FSM_IDLE;
        else
            state <= state_next;
    end
    
    always @(*) begin
        state_next = state;
        case (state)
            FSM_IDLE: begin
                if (start_pulse && load_wt_mode)
                    state_next = FSM_LOAD_WEIGHTS;
                else if (start_pulse && !load_wt_mode)
                    state_next = FSM_PROCESS;
            end
            FSM_LOAD_WEIGHTS: begin
                if (s_axis_tvalid && s_axis_tlast)
                    state_next = FSM_DONE;
            end
            FSM_PROCESS: begin
                if (pixel_counter >= reg_num_pixels && reg_num_pixels > 0)
                    state_next = FSM_DONE;
            end
            FSM_DONE: begin
                if (!start_pulse)  // Wait for PS to clear start bit
                    state_next = FSM_IDLE;
            end
            default: state_next = FSM_IDLE;
        endcase
    end
    
    // Status register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_status <= 32'h1;  // idle=1
            done_flag  <= 1'b0;
        end else begin
            case (state)
                FSM_IDLE:         begin reg_status <= 32'h1; done_flag <= 1'b0; end  // idle
                FSM_LOAD_WEIGHTS: begin reg_status <= 32'h0; end  // busy
                FSM_PROCESS:      begin reg_status <= 32'h0; end  // busy
                FSM_DONE:         begin reg_status <= 32'h3; done_flag <= 1'b1; end  // idle + done
                default:          begin reg_status <= 32'h1; end
            endcase
        end
    end
    
    assign o_interrupt = done_flag;
    
    // =====================================================================
    // Weight Buffer (BRAM)
    // =====================================================================
    reg signed [DATA_WIDTH-1:0] weight_buf [0:WEIGHT_BUF_DEPTH-1];
    reg [15:0] wt_write_ptr;
    reg [15:0] wt_read_ptr;
    
    // Weight loading
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wt_write_ptr <= 0;
        end else if (state == FSM_LOAD_WEIGHTS && s_axis_tvalid) begin
            // Pack 4 INT8 weights per 32-bit AXI word
            weight_buf[wt_write_ptr]   <= s_axis_tdata[7:0];
            weight_buf[wt_write_ptr+1] <= s_axis_tdata[15:8];
            weight_buf[wt_write_ptr+2] <= s_axis_tdata[23:16];
            weight_buf[wt_write_ptr+3] <= s_axis_tdata[31:24];
            wt_write_ptr <= wt_write_ptr + 4;
        end else if (state == FSM_IDLE) begin
            wt_write_ptr <= 0;
        end
    end
    
    // Read 9 weights for 3x3 kernel
    wire signed [DATA_WIDTH-1:0] w0 = weight_buf[wt_read_ptr + 0];
    wire signed [DATA_WIDTH-1:0] w1 = weight_buf[wt_read_ptr + 1];
    wire signed [DATA_WIDTH-1:0] w2 = weight_buf[wt_read_ptr + 2];
    wire signed [DATA_WIDTH-1:0] w3 = weight_buf[wt_read_ptr + 3];
    wire signed [DATA_WIDTH-1:0] w4 = weight_buf[wt_read_ptr + 4];
    wire signed [DATA_WIDTH-1:0] w5 = weight_buf[wt_read_ptr + 5];
    wire signed [DATA_WIDTH-1:0] w6 = weight_buf[wt_read_ptr + 6];
    wire signed [DATA_WIDTH-1:0] w7 = weight_buf[wt_read_ptr + 7];
    wire signed [DATA_WIDTH-1:0] w8 = weight_buf[wt_read_ptr + 8];
    
    // Bias stored after kernel weights (offset 9)
    wire signed [ACC_WIDTH-1:0] bias_val = {{24{weight_buf[wt_read_ptr + 9][7]}}, 
                                             weight_buf[wt_read_ptr + 9]};
    
    // =====================================================================
    // Input Data Extraction (AXI-Stream -> pixels)
    // =====================================================================
    wire input_accept = (state == FSM_PROCESS) && s_axis_tvalid;
    wire signed [DATA_WIDTH-1:0] input_pixel = s_axis_tdata[DATA_WIDTH-1:0];
    
    // Pixel counter
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            pixel_counter <= 0;
        else if (state == FSM_IDLE)
            pixel_counter <= 0;
        else if (input_accept)
            pixel_counter <= pixel_counter + 1;
    end
    
    // =====================================================================
    // Compute Pipeline: Line Buffer -> Conv PE -> Activation -> Pooling
    // =====================================================================
    
    // --- Line Buffer ---
    wire signed [DATA_WIDTH-1:0] win_0, win_1, win_2;
    wire signed [DATA_WIDTH-1:0] win_3, win_4, win_5;
    wire signed [DATA_WIDTH-1:0] win_6, win_7, win_8;
    wire                         lb_valid;
    wire                         lb_ready;
    
    line_buffer #(
        .DATA_WIDTH  (DATA_WIDTH),
        .IMG_WIDTH   (MAX_IMG_WIDTH),
        .KERNEL_SIZE (3)
    ) u_line_buffer (
        .clk          (clk),
        .rst_n        (rst_n),
        .i_img_width  (img_w),
        .i_img_height (img_h),
        .i_padding_en (1'b0),
        .i_pixel      (input_pixel),
        .i_valid      (input_accept),
        .i_ready      (lb_ready),
        .o_win_0      (win_0), .o_win_1 (win_1), .o_win_2 (win_2),
        .o_win_3      (win_3), .o_win_4 (win_4), .o_win_5 (win_5),
        .o_win_6      (win_6), .o_win_7 (win_7), .o_win_8 (win_8),
        .o_valid      (lb_valid)
    );
    
    // --- Conv PE ---
    wire signed [DATA_WIDTH-1:0] conv_out;
    wire                         conv_valid;
    
    conv_pe #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ACC_WIDTH   (ACC_WIDTH),
        .KERNEL_SIZE (3)
    ) u_conv_pe (
        .clk       (clk),
        .rst_n     (rst_n),
        .i_pixel_0 (win_0), .i_pixel_1 (win_1), .i_pixel_2 (win_2),
        .i_pixel_3 (win_3), .i_pixel_4 (win_4), .i_pixel_5 (win_5),
        .i_pixel_6 (win_6), .i_pixel_7 (win_7), .i_pixel_8 (win_8),
        .i_weight_0(w0), .i_weight_1(w1), .i_weight_2(w2),
        .i_weight_3(w3), .i_weight_4(w4), .i_weight_5(w5),
        .i_weight_6(w6), .i_weight_7(w7), .i_weight_8(w8),
        .i_bias    (bias_val),
        .i_shift   (shift_amt),
        .i_valid   (lb_valid),
        .o_data    (conv_out),
        .o_valid   (conv_valid)
    );
    
    // --- Activation ---
    wire signed [DATA_WIDTH-1:0] act_out;
    wire                         act_valid;
    
    activation #(
        .DATA_WIDTH(DATA_WIDTH)
    ) u_activation (
        .clk       (clk),
        .rst_n     (rst_n),
        .i_act_mode(act_mode),
        .i_data    (conv_out),
        .i_valid   (conv_valid),
        .o_data    (act_out),
        .o_valid   (act_valid)
    );
    
    // --- Pooling ---
    wire signed [DATA_WIDTH-1:0] pool_out;
    wire                         pool_valid;
    
    pooling #(
        .DATA_WIDTH(DATA_WIDTH)
    ) u_pooling (
        .clk        (clk),
        .rst_n      (rst_n),
        .i_pool_en  (pool_en),
        .i_img_width(img_w),
        .i_data     (act_out),
        .i_valid    (act_valid),
        .o_data     (pool_out),
        .o_valid    (pool_valid)
    );
    
    // =====================================================================
    // Output to AXI-Stream Master
    // =====================================================================
    assign m_axis_tdata  = {{(AXI_DATA_W-DATA_WIDTH){pool_out[DATA_WIDTH-1]}}, pool_out};
    assign m_axis_tvalid = pool_valid && (state == FSM_PROCESS);
    assign m_axis_tlast  = pool_valid && (pixel_counter >= reg_num_pixels - 1);
    assign m_axis_tkeep  = {(AXI_DATA_W/8){1'b1}};
    
    // Output counter
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            output_counter <= 0;
        else if (state == FSM_IDLE)
            output_counter <= 0;
        else if (pool_valid)
            output_counter <= output_counter + 1;
    end
    
    // Backpressure from output DMA to input
    assign s_axis_tready = (state == FSM_LOAD_WEIGHTS) ? 1'b1 :
                           (state == FSM_PROCESS)      ? m_axis_tready : 
                           1'b0;

endmodule
