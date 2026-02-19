//============================================================================
// Testbench: tb_conv_pe - Convolution PE Verification
// Project: CNN Accelerator for PYNQ Z2
//============================================================================
`timescale 1ns / 1ps

module tb_conv_pe;

    parameter DATA_WIDTH = 8;
    parameter ACC_WIDTH  = 32;
    
    reg clk, rst_n;
    
    // Inputs
    reg signed [DATA_WIDTH-1:0] pixel [0:8];
    reg signed [DATA_WIDTH-1:0] weight [0:8];
    reg signed [ACC_WIDTH-1:0]  bias;
    reg [7:0] shift;
    reg i_valid;
    
    // Outputs
    wire signed [DATA_WIDTH-1:0] o_data;
    wire o_valid;
    
    // DUT instantiation
    conv_pe #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .i_pixel_0(pixel[0]), .i_pixel_1(pixel[1]), .i_pixel_2(pixel[2]),
        .i_pixel_3(pixel[3]), .i_pixel_4(pixel[4]), .i_pixel_5(pixel[5]),
        .i_pixel_6(pixel[6]), .i_pixel_7(pixel[7]), .i_pixel_8(pixel[8]),
        .i_weight_0(weight[0]), .i_weight_1(weight[1]), .i_weight_2(weight[2]),
        .i_weight_3(weight[3]), .i_weight_4(weight[4]), .i_weight_5(weight[5]),
        .i_weight_6(weight[6]), .i_weight_7(weight[7]), .i_weight_8(weight[8]),
        .i_bias(bias), .i_shift(shift),
        .i_valid(i_valid),
        .o_data(o_data), .o_valid(o_valid)
    );
    
    // Clock generation: 100 MHz
    initial clk = 0;
    always #5 clk = ~clk;
    
    // Expected result tracking
    integer expected;
    integer actual;
    integer pass_count = 0;
    integer fail_count = 0;
    integer test_num = 0;
    
    task run_test;
        input [80*8-1:0] test_name;
        input signed [DATA_WIDTH-1:0] p0, p1, p2, p3, p4, p5, p6, p7, p8;
        input signed [DATA_WIDTH-1:0] w0, w1, w2, w3, w4, w5, w6, w7, w8;
        input signed [ACC_WIDTH-1:0]  b;
        input [7:0]                   s;
        input signed [DATA_WIDTH-1:0] expect_out;
        begin
            test_num = test_num + 1;
            @(posedge clk);
            pixel[0] = p0; pixel[1] = p1; pixel[2] = p2;
            pixel[3] = p3; pixel[4] = p4; pixel[5] = p5;
            pixel[6] = p6; pixel[7] = p7; pixel[8] = p8;
            weight[0] = w0; weight[1] = w1; weight[2] = w2;
            weight[3] = w3; weight[4] = w4; weight[5] = w5;
            weight[6] = w6; weight[7] = w7; weight[8] = w8;
            bias = b; shift = s;
            i_valid = 1;
            @(posedge clk);
            i_valid = 0;
            
            // Wait for pipeline (3 stages)
            repeat(3) @(posedge clk);
            
            if (o_valid) begin
                if (o_data == expect_out) begin
                    $display("[PASS] Test %0d: %0s => output=%0d (expected=%0d)", 
                             test_num, test_name, o_data, expect_out);
                    pass_count = pass_count + 1;
                end else begin
                    $display("[FAIL] Test %0d: %0s => output=%0d (expected=%0d)", 
                             test_num, test_name, o_data, expect_out);
                    fail_count = fail_count + 1;
                end
            end else begin
                $display("[FAIL] Test %0d: %0s => o_valid not asserted!", test_num, test_name);
                fail_count = fail_count + 1;
            end
            
            @(posedge clk);
        end
    endtask

    initial begin
        // Initialize
        rst_n = 0;
        i_valid = 0;
        bias = 0; shift = 0;
        
        repeat(5) @(posedge clk);
        rst_n = 1;
        repeat(2) @(posedge clk);
        
        $display("========================================");
        $display("   Conv PE Testbench Starting");
        $display("========================================");
        
        // Test 1: All ones, identity kernel (center=1, rest=0)
        // Expected: 1*1 = 1, shift=0 -> output=1
        run_test("Identity kernel",
            1,1,1, 1,1,1, 1,1,1,    // pixels = all 1
            0,0,0, 0,1,0, 0,0,0,    // weights = center=1 only
            0, 0, 1);                // bias=0, shift=0, expect=1
        
        // Test 2: Simple multiply-accumulate
        // pixels=2, weights=1, sum=2*1*9=18, shift=0 -> saturate? 18 fits in INT8
        run_test("Uniform MAC",
            2,2,2, 2,2,2, 2,2,2,    // pixels = all 2
            1,1,1, 1,1,1, 1,1,1,    // weights = all 1
            0, 0, 18);              // bias=0, shift=0, expect=18
        
        // Test 3: With bias
        // sum=9*1*1=9 + bias=10 = 19, shift=0 -> 19
        run_test("With bias",
            1,1,1, 1,1,1, 1,1,1,
            1,1,1, 1,1,1, 1,1,1,
            10, 0, 19);
        
        // Test 4: With right shift (requantization)
        // sum=9*10*10=900 + bias=0, shift=4 -> 900>>4 = 56
        run_test("Requantized output",
            10,10,10, 10,10,10, 10,10,10,
            10,10,10, 10,10,10, 10,10,10,
            0, 4, 56);
        
        // Test 5: Negative weights
        // sum = 9 * 5 * (-1) = -45, shift=0 -> saturate to -45
        run_test("Negative weights",
            5,5,5, 5,5,5, 5,5,5,
            -1,-1,-1, -1,-1,-1, -1,-1,-1,
            0, 0, -45);
        
        // Test 6: Saturation positive
        // sum = 9 * 127 * 127 = 145,161 >> shift=8 = 567 -> saturate to 127
        run_test("Positive saturation",
            127,127,127, 127,127,127, 127,127,127,
            127,127,127, 127,127,127, 127,127,127,
            0, 8, 127);
        
        // Summary
        $display("========================================");
        $display("   Results: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("========================================");
        
        if (fail_count == 0)
            $display("ALL TESTS PASSED!");
        else
            $display("SOME TESTS FAILED!");
        
        $finish;
    end
    
    // Dump waveforms
    initial begin
        $dumpfile("tb_conv_pe.vcd");
        $dumpvars(0, tb_conv_pe);
    end

endmodule
