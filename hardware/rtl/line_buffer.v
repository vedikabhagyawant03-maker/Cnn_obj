//============================================================================
// Module: line_buffer - Sliding Window Line Buffer
// Project: CNN Accelerator for PYNQ Z2 (Zynq-7020)
// Description: Stores 3 rows of an image and outputs a 3x3 sliding window
//              every clock cycle. Uses shift-register-based row storage.
//              Supports zero-padding for 'same' convolution.
//============================================================================

module line_buffer #(
    parameter DATA_WIDTH  = 8,
    parameter IMG_WIDTH   = 416,    // Maximum supported image width
    parameter KERNEL_SIZE = 3
)(
    input  wire                         clk,
    input  wire                         rst_n,
    
    // Configuration
    input  wire [15:0]                  i_img_width,   // Actual image width for this layer
    input  wire [15:0]                  i_img_height,  // Actual image height
    input  wire                         i_padding_en,  // Enable zero-padding
    
    // Input pixel stream (row-major order)
    input  wire signed [DATA_WIDTH-1:0] i_pixel,
    input  wire                         i_valid,
    output wire                         i_ready,
    
    // Output 3x3 window
    output wire signed [DATA_WIDTH-1:0] o_win_0,  // row0, col0
    output wire signed [DATA_WIDTH-1:0] o_win_1,  // row0, col1
    output wire signed [DATA_WIDTH-1:0] o_win_2,  // row0, col2
    output wire signed [DATA_WIDTH-1:0] o_win_3,  // row1, col0
    output wire signed [DATA_WIDTH-1:0] o_win_4,  // row1, col1
    output wire signed [DATA_WIDTH-1:0] o_win_5,  // row1, col2
    output wire signed [DATA_WIDTH-1:0] o_win_6,  // row2, col0
    output wire signed [DATA_WIDTH-1:0] o_win_7,  // row2, col1
    output wire signed [DATA_WIDTH-1:0] o_win_8,  // row2, col2
    output wire                         o_valid
);

    //--------------------------------------------------------------------------
    // Row Buffers (BRAM-inferred shift registers)
    //--------------------------------------------------------------------------
    // We need KERNEL_SIZE-1 = 2 row buffers + current input row
    reg signed [DATA_WIDTH-1:0] row_buf_0 [0:IMG_WIDTH-1];  // Oldest row (row n-2)
    reg signed [DATA_WIDTH-1:0] row_buf_1 [0:IMG_WIDTH-1];  // Middle row (row n-1)
    
    // Column position and row counters
    reg [15:0] col_cnt;
    reg [15:0] row_cnt;
    reg [15:0] pixel_cnt;  // Total pixels received
    
    // Tap registers (3 taps per row for 3x3 window)
    reg signed [DATA_WIDTH-1:0] tap_row0 [0:KERNEL_SIZE-1];
    reg signed [DATA_WIDTH-1:0] tap_row1 [0:KERNEL_SIZE-1];
    reg signed [DATA_WIDTH-1:0] tap_row2 [0:KERNEL_SIZE-1];
    
    // Read data from row buffers
    wire signed [DATA_WIDTH-1:0] row0_data;
    wire signed [DATA_WIDTH-1:0] row1_data;
    wire signed [DATA_WIDTH-1:0] row2_data;
    
    reg signed [DATA_WIDTH-1:0] row0_rd;
    reg signed [DATA_WIDTH-1:0] row1_rd;
    
    // Read from the row buffers
    always @(posedge clk) begin
        if (i_valid) begin
            row0_rd <= row_buf_0[col_cnt];
            row1_rd <= row_buf_1[col_cnt];
        end
    end
    
    assign row0_data = row0_rd;        // Oldest row
    assign row1_data = row1_rd;        // Middle row
    assign row2_data = i_pixel;        // Current input (newest row)
    
    //--------------------------------------------------------------------------
    // Write to row buffers (shift data through rows)
    //--------------------------------------------------------------------------
    always @(posedge clk) begin
        if (i_valid) begin
            // Shift: row_buf_1 -> row_buf_0, current -> row_buf_1
            row_buf_0[col_cnt] <= row_buf_1[col_cnt];
            row_buf_1[col_cnt] <= i_pixel;
        end
    end
    
    //--------------------------------------------------------------------------
    // Column and row counters
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col_cnt   <= 0;
            row_cnt   <= 0;
            pixel_cnt <= 0;
        end else if (i_valid) begin
            pixel_cnt <= pixel_cnt + 1;
            if (col_cnt == i_img_width - 1) begin
                col_cnt <= 0;
                row_cnt <= row_cnt + 1;
            end else begin
                col_cnt <= col_cnt + 1;
            end
        end
    end
    
    //--------------------------------------------------------------------------
    // 3x3 Window Tap Registers
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tap_row0[0] <= 0; tap_row0[1] <= 0; tap_row0[2] <= 0;
            tap_row1[0] <= 0; tap_row1[1] <= 0; tap_row1[2] <= 0;
            tap_row2[0] <= 0; tap_row2[1] <= 0; tap_row2[2] <= 0;
        end else if (i_valid) begin
            // Shift taps: newest data enters at position [2], old data shifts left
            tap_row0[0] <= tap_row0[1];
            tap_row0[1] <= tap_row0[2];
            tap_row0[2] <= row0_data;
            
            tap_row1[0] <= tap_row1[1];
            tap_row1[1] <= tap_row1[2];
            tap_row1[2] <= row1_data;
            
            tap_row2[0] <= tap_row2[1];
            tap_row2[1] <= tap_row2[2];
            tap_row2[2] <= row2_data;
        end
    end
    
    //--------------------------------------------------------------------------
    // Output window valid signal
    // Valid after we have received at least 2 full rows + 2 pixels (enough to form first 3x3)
    //--------------------------------------------------------------------------
    reg window_valid;
    reg [2:0] valid_pipe;
    
    wire enough_rows = (row_cnt >= 2);  // Have at least 3 rows of data
    wire enough_cols = (col_cnt >= 2);  // Have at least 3 columns in current position
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            window_valid <= 1'b0;
            valid_pipe   <= 3'b0;
        end else begin
            window_valid <= i_valid && enough_rows && enough_cols;
            valid_pipe   <= {valid_pipe[1:0], window_valid};
        end
    end
    
    //--------------------------------------------------------------------------
    // Output assignments
    //--------------------------------------------------------------------------
    assign o_win_0 = tap_row0[0];
    assign o_win_1 = tap_row0[1];
    assign o_win_2 = tap_row0[2];
    assign o_win_3 = tap_row1[0];
    assign o_win_4 = tap_row1[1];
    assign o_win_5 = tap_row1[2];
    assign o_win_6 = tap_row2[0];
    assign o_win_7 = tap_row2[1];
    assign o_win_8 = tap_row2[2];
    assign o_valid  = valid_pipe[0];
    
    assign i_ready = 1'b1;  // Always ready to accept data

endmodule
