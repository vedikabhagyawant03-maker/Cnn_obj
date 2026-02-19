//============================================================================
// Module: conv_pe - Convolution Processing Element
// Project: CNN Accelerator for PYNQ Z2 (Zynq-7020)
// Description: 3x3 convolution PE with 9 parallel MAC units.
//              INT8 weights x INT8 activations -> INT32 accumulator -> INT8 output
//              3-stage pipeline: Multiply -> Accumulate -> Bias+Shift+Saturate
//============================================================================

module conv_pe #(
    parameter DATA_WIDTH  = 8,
    parameter ACC_WIDTH   = 32,
    parameter KERNEL_SIZE = 3,
    parameter NUM_MACS    = KERNEL_SIZE * KERNEL_SIZE  // 9
)(
    input  wire                          clk,
    input  wire                          rst_n,
    
    // Input pixels (3x3 window from line buffer)
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_0,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_1,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_2,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_3,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_4,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_5,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_6,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_7,
    input  wire signed [DATA_WIDTH-1:0]  i_pixel_8,
    
    // Weights (3x3 kernel)
    input  wire signed [DATA_WIDTH-1:0]  i_weight_0,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_1,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_2,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_3,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_4,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_5,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_6,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_7,
    input  wire signed [DATA_WIDTH-1:0]  i_weight_8,
    
    // Bias (32-bit for full precision)
    input  wire signed [ACC_WIDTH-1:0]   i_bias,
    
    // Requantization shift amount
    input  wire [7:0]                    i_shift,
    
    // Handshake
    input  wire                          i_valid,
    output wire signed [DATA_WIDTH-1:0]  o_data,
    output wire                          o_valid
);

    //--------------------------------------------------------------------------
    // Stage 1: Multiply (9 parallel multipliers)
    //--------------------------------------------------------------------------
    reg signed [2*DATA_WIDTH-1:0] mult_result [0:NUM_MACS-1];
    reg                           stage1_valid;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mult_result[0] <= 0; mult_result[1] <= 0; mult_result[2] <= 0;
            mult_result[3] <= 0; mult_result[4] <= 0; mult_result[5] <= 0;
            mult_result[6] <= 0; mult_result[7] <= 0; mult_result[8] <= 0;
            stage1_valid   <= 1'b0;
        end else begin
            mult_result[0] <= i_pixel_0 * i_weight_0;
            mult_result[1] <= i_pixel_1 * i_weight_1;
            mult_result[2] <= i_pixel_2 * i_weight_2;
            mult_result[3] <= i_pixel_3 * i_weight_3;
            mult_result[4] <= i_pixel_4 * i_weight_4;
            mult_result[5] <= i_pixel_5 * i_weight_5;
            mult_result[6] <= i_pixel_6 * i_weight_6;
            mult_result[7] <= i_pixel_7 * i_weight_7;
            mult_result[8] <= i_pixel_8 * i_weight_8;
            stage1_valid   <= i_valid;
        end
    end

    //--------------------------------------------------------------------------
    // Stage 2: Accumulate (adder tree + bias)
    //--------------------------------------------------------------------------
    reg signed [ACC_WIDTH-1:0] acc_result;
    reg                        stage2_valid;
    
    // Adder tree: sum all 9 products + bias
    wire signed [ACC_WIDTH-1:0] sum_level1_0 = {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[0][2*DATA_WIDTH-1]}}, mult_result[0]} + 
                                               {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[1][2*DATA_WIDTH-1]}}, mult_result[1]};
    wire signed [ACC_WIDTH-1:0] sum_level1_1 = {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[2][2*DATA_WIDTH-1]}}, mult_result[2]} + 
                                               {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[3][2*DATA_WIDTH-1]}}, mult_result[3]};
    wire signed [ACC_WIDTH-1:0] sum_level1_2 = {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[4][2*DATA_WIDTH-1]}}, mult_result[4]} + 
                                               {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[5][2*DATA_WIDTH-1]}}, mult_result[5]};
    wire signed [ACC_WIDTH-1:0] sum_level1_3 = {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[6][2*DATA_WIDTH-1]}}, mult_result[6]} + 
                                               {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[7][2*DATA_WIDTH-1]}}, mult_result[7]};
    wire signed [ACC_WIDTH-1:0] sum_level1_4 = {{(ACC_WIDTH-2*DATA_WIDTH){mult_result[8][2*DATA_WIDTH-1]}}, mult_result[8]};
    
    wire signed [ACC_WIDTH-1:0] sum_level2_0 = sum_level1_0 + sum_level1_1;
    wire signed [ACC_WIDTH-1:0] sum_level2_1 = sum_level1_2 + sum_level1_3;
    
    wire signed [ACC_WIDTH-1:0] sum_level3   = sum_level2_0 + sum_level2_1 + sum_level1_4;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_result   <= 0;
            stage2_valid <= 1'b0;
        end else begin
            acc_result   <= sum_level3 + i_bias;
            stage2_valid <= stage1_valid;
        end
    end

    //--------------------------------------------------------------------------
    // Stage 3: Requantize (right shift) + Saturate to INT8
    //--------------------------------------------------------------------------
    reg signed [DATA_WIDTH-1:0] out_data;
    reg                         out_valid;
    
    wire signed [ACC_WIDTH-1:0] shifted = acc_result >>> i_shift;
    
    // Saturation to INT8 range [-128, +127]
    wire overflow_pos = (shifted > $signed(32'd127));
    wire overflow_neg = (shifted < $signed(-32'd128));
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_data  <= 0;
            out_valid <= 1'b0;
        end else begin
            if (overflow_pos)
                out_data <= 8'sd127;
            else if (overflow_neg)
                out_data <= -8'sd128;
            else
                out_data <= shifted[DATA_WIDTH-1:0];
            out_valid <= stage2_valid;
        end
    end
    
    assign o_data  = out_data;
    assign o_valid = out_valid;

endmodule
