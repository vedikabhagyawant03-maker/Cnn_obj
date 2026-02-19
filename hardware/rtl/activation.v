//============================================================================
// Module: activation - Hardware Activation Function Unit
// Project: CNN Accelerator for PYNQ Z2 (Zynq-7020)
// Description: Implements ReLU and Leaky ReLU activation functions.
//              Single-cycle latency (registered output).
//              Leaky ReLU uses arithmetic right-shift by 3 (~0.125x approx).
//============================================================================

module activation #(
    parameter DATA_WIDTH = 8
)(
    input  wire                         clk,
    input  wire                         rst_n,
    
    // Configuration
    input  wire [1:0]                   i_act_mode,  // 0=bypass, 1=ReLU, 2=LeakyReLU
    
    // Data path
    input  wire signed [DATA_WIDTH-1:0] i_data,
    input  wire                         i_valid,
    output reg  signed [DATA_WIDTH-1:0] o_data,
    output reg                          o_valid
);

    // Leaky ReLU slope approximation: x * 0.125 = x >>> 3
    wire signed [DATA_WIDTH-1:0] leaky_val = i_data >>> 3;
    
    // Determine if input is negative
    wire is_negative = i_data[DATA_WIDTH-1];
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_data  <= {DATA_WIDTH{1'b0}};
            o_valid <= 1'b0;
        end else begin
            o_valid <= i_valid;
            
            case (i_act_mode)
                2'd0: begin  // Bypass (no activation)
                    o_data <= i_data;
                end
                
                2'd1: begin  // ReLU: max(0, x)
                    o_data <= is_negative ? {DATA_WIDTH{1'b0}} : i_data;
                end
                
                2'd2: begin  // Leaky ReLU: x < 0 ? x*0.125 : x
                    o_data <= is_negative ? leaky_val : i_data;
                end
                
                default: begin  // Default to bypass
                    o_data <= i_data;
                end
            endcase
        end
    end

endmodule
