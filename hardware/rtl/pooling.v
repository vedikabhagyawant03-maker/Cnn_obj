//============================================================================
// Module: pooling - Max/Average Pooling Unit
// Project: CNN Accelerator for PYNQ Z2 (Zynq-7020)
// Description: 2x2 max pooling with stride 2. Reduces spatial dimensions by 2x.
//              Accumulates 4 values (2x2 window) then outputs max.
//              Bypassable via pool_en signal.
//============================================================================

module pooling #(
    parameter DATA_WIDTH = 8
)(
    input  wire                         clk,
    input  wire                         rst_n,
    
    // Configuration
    input  wire                         i_pool_en,     // 0=bypass, 1=enable max pool
    input  wire [15:0]                  i_img_width,   // Feature map width (before pooling)
    
    // Input data stream
    input  wire signed [DATA_WIDTH-1:0] i_data,
    input  wire                         i_valid,
    
    // Output data stream 
    output reg  signed [DATA_WIDTH-1:0] o_data,
    output reg                          o_valid
);

    // Position counters for 2x2 window tracking
    reg [15:0] col_cnt;
    reg [15:0] row_cnt;
    
    // Storage for accumulating 2x2 window
    // We need to store the max of the first row pair,
    // then compare with second row pair
    reg signed [DATA_WIDTH-1:0] row_max_buf [0:255];  // Max of row pairs (max width/2 = 208)
    reg signed [DATA_WIDTH-1:0] pair_max;
    
    // Determine position within 2x2 window
    wire is_even_col = ~col_cnt[0];   // col % 2 == 0
    wire is_even_row = ~row_cnt[0];   // row % 2 == 0
    wire is_odd_col  = col_cnt[0];
    wire is_odd_row  = row_cnt[0];
    
    // Column/row counter management
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col_cnt <= 0;
            row_cnt <= 0;
        end else if (i_valid && i_pool_en) begin
            if (col_cnt == i_img_width - 1) begin
                col_cnt <= 0;
                row_cnt <= row_cnt + 1;
            end else begin
                col_cnt <= col_cnt + 1;
            end
        end
    end
    
    // 2x2 Max Pooling Logic
    // Process: collect pairs across columns, then compare across rows
    reg signed [DATA_WIDTH-1:0] col_pair_max;
    
    // First: column-wise max (compare pairs in same row)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col_pair_max <= {1'b1, {(DATA_WIDTH-1){1'b0}}};  // Min value
        end else if (i_valid && i_pool_en) begin
            if (is_even_col) begin
                // First element of pair: just store it  
                col_pair_max <= i_data;
            end
            // When odd col, we compute max in combinational logic below
        end
    end
    
    // Max of column pair
    wire signed [DATA_WIDTH-1:0] current_col_max;
    assign current_col_max = (i_data > col_pair_max) ? i_data : col_pair_max;
    
    // Row buffer: store first row's column-pair max values
    wire [15:0] buf_addr = col_cnt >> 1;  // Divide by 2 for pooled output position
    
    always @(posedge clk) begin
        if (i_valid && i_pool_en && is_odd_col && is_even_row) begin
            // First row of 2x2: store the column-pair max
            row_max_buf[buf_addr] <= current_col_max;
        end
    end
    
    // Read stored first-row max
    reg signed [DATA_WIDTH-1:0] stored_row_max;
    always @(posedge clk) begin
        if (i_valid && i_pool_en && is_odd_col && is_odd_row) begin
            stored_row_max <= row_max_buf[buf_addr];
        end
    end
    
    // Final output: max of current row pair max and stored row pair max
    wire signed [DATA_WIDTH-1:0] final_max;
    assign final_max = (current_col_max > stored_row_max) ? current_col_max : stored_row_max;
    
    // Output control
    // Output valid only on odd row, odd col (bottom-right of each 2x2 window)
    reg pool_out_valid_d;
    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            o_data  <= 0;
            o_valid <= 1'b0;
            pool_out_valid_d <= 1'b0;
        end else if (!i_pool_en) begin
            // Bypass mode: pass through directly
            o_data  <= i_data;
            o_valid <= i_valid;
        end else begin
            pool_out_valid_d <= i_valid && is_odd_col && is_odd_row;
            if (pool_out_valid_d) begin
                o_data  <= final_max;
                o_valid <= 1'b1;
            end else begin
                o_valid <= 1'b0;
            end
        end
    end

endmodule
