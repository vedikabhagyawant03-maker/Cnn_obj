#=============================================================================
# Vivado TCL Build Script for CNN Accelerator on PYNQ Z2
# Part: xc7z020clg400-1
# Project: CNN Object Detection Accelerator
#=============================================================================

# Configuration
set project_name  "cnn_accel_pynqz2"
set project_dir   "d:/Cnn_obj/hardware/vivado_project"
set rtl_dir       "d:/Cnn_obj/hardware/rtl"
set constr_dir    "d:/Cnn_obj/hardware/constraints"
set output_dir    "d:/Cnn_obj/hardware/output"
set part          "xc7z020clg400-1"
set board         "tul.com.tw:pynq-z2:part0:1.0"

# =============================================================================
# Step 1: Create Project
# =============================================================================
puts "============================================"
puts "  Step 1: Creating Vivado Project"
puts "============================================"

# Remove old project if exists
file delete -force $project_dir

create_project $project_name $project_dir -part $part -force

# Try to set board part (may fail if board files not installed)
catch {set_property BOARD_PART $board [current_project]}

set_property target_language Verilog [current_project]
set_property simulator_language Verilog [current_project]

# =============================================================================
# Step 2: Add RTL Sources
# =============================================================================
puts "============================================"
puts "  Step 2: Adding RTL Sources"
puts "============================================"

add_files -norecurse [glob $rtl_dir/*.v]
update_compile_order -fileset sources_1

# Set top module
set_property top cnn_accel_top [current_fileset]

# =============================================================================
# Step 3: Add Constraints
# =============================================================================
puts "============================================"
puts "  Step 3: Adding Constraints"
puts "============================================"

add_files -fileset constrs_1 -norecurse $constr_dir/pynq_z2.xdc

# =============================================================================
# Step 4: Create Block Design
# =============================================================================
puts "============================================"
puts "  Step 4: Creating Block Design"
puts "============================================"

create_bd_design "design_1"

# --- Add Zynq PS ---
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]

# Configure PS for PYNQ Z2
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {1} \
    CONFIG.PCW_IRQ_F2P_INTR {1} \
    CONFIG.PCW_IMPORT_BOARD_PRESET {1} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
    CONFIG.PCW_QSPI_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_ENET0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_SD0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_UART0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_USB0_PERIPHERAL_ENABLE {1} \
    CONFIG.PCW_GPIO_MIO_GPIO_ENABLE {1} \
] $ps7

# Apply board automation if board preset is available
catch {apply_board_connection -board_interface "ddr" -ip_intf "processing_system7_0/DDR" -diagram "design_1"}
catch {apply_board_connection -board_interface "fixed_io" -ip_intf "processing_system7_0/FIXED_IO" -diagram "design_1"}

# --- Add AXI DMA ---
set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_mm2s_burst_size {256} \
    CONFIG.c_s2mm_burst_size {256} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_include_s2mm {1} \
] $dma

# --- Add CNN Accelerator as RTL Module ---
# Package the CNN accelerator RTL as an IP module reference
create_bd_cell -type module -reference cnn_accel_top cnn_accel_0

# --- Add AXI Interconnect for GP port ---
set axi_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0]
set_property -dict [list CONFIG.NUM_MI {2}] $axi_ic

# --- Add AXI SmartConnect for HP port ---
set axi_sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_0]
set_property -dict [list CONFIG.NUM_SI {2}] $axi_sc

# --- Add Processor System Reset ---
set ps_rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0]

# --- Add Concat for Interrupts ---
set concat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_0]
set_property -dict [list CONFIG.NUM_PORTS {3}] $concat

# =============================================================================
# Step 5: Connect Block Design
# =============================================================================
puts "============================================"
puts "  Step 5: Connecting Block Design"
puts "============================================"

# Clock and Reset connections
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] \
    [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
    [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK] \
    [get_bd_pins axi_interconnect_0/ACLK] \
    [get_bd_pins axi_interconnect_0/S00_ACLK] \
    [get_bd_pins axi_interconnect_0/M00_ACLK] \
    [get_bd_pins axi_interconnect_0/M01_ACLK] \
    [get_bd_pins smartconnect_0/aclk] \
    [get_bd_pins axi_dma_0/s_axi_lite_aclk] \
    [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] \
    [get_bd_pins axi_dma_0/m_axi_s2mm_aclk] \
    [get_bd_pins cnn_accel_0/clk] \
    [get_bd_pins proc_sys_reset_0/slowest_sync_clk]

connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] \
    [get_bd_pins proc_sys_reset_0/ext_reset_in]

connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
    [get_bd_pins axi_interconnect_0/ARESETN] \
    [get_bd_pins axi_interconnect_0/S00_ARESETN] \
    [get_bd_pins axi_interconnect_0/M00_ARESETN] \
    [get_bd_pins axi_interconnect_0/M01_ARESETN] \
    [get_bd_pins smartconnect_0/aresetn] \
    [get_bd_pins cnn_accel_0/rst_n]

# PS GP0 -> AXI Interconnect -> DMA (M00) + CNN (M01)
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] \
    [get_bd_intf_pins axi_interconnect_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M00_AXI] \
    [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M01_AXI] \
    [get_bd_intf_pins cnn_accel_0/s_axi_lite]

# DMA MM2S/S2MM -> SmartConnect -> PS HP0
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] \
    [get_bd_intf_pins smartconnect_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] \
    [get_bd_intf_pins smartconnect_0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] \
    [get_bd_intf_pins processing_system7_0/S_AXI_HP0]

# DMA Stream connections to CNN Accelerator
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] \
    [get_bd_intf_pins cnn_accel_0/s_axis]
connect_bd_intf_net [get_bd_intf_pins cnn_accel_0/m_axis] \
    [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]

# Interrupts
connect_bd_net [get_bd_pins axi_dma_0/mm2s_introut] [get_bd_pins xlconcat_0/In0]
connect_bd_net [get_bd_pins axi_dma_0/s2mm_introut] [get_bd_pins xlconcat_0/In1]
connect_bd_net [get_bd_pins cnn_accel_0/o_interrupt] [get_bd_pins xlconcat_0/In2]
connect_bd_net [get_bd_pins xlconcat_0/dout] \
    [get_bd_pins processing_system7_0/IRQ_F2P]

# =============================================================================
# Step 6: Assign Addresses
# =============================================================================
puts "============================================"
puts "  Step 6: Assigning Addresses"
puts "============================================"

assign_bd_address
# Manually set key address ranges
catch {
    set_property offset 0x40400000 [get_bd_addr_segs {processing_system7_0/Data/SEG_axi_dma_0_Reg}]
    set_property offset 0x43C00000 [get_bd_addr_segs {processing_system7_0/Data/SEG_cnn_accel_0_reg0}]
}

# =============================================================================
# Step 7: Validate and Save
# =============================================================================
puts "============================================"
puts "  Step 7: Validating Block Design"
puts "============================================"

validate_bd_design
save_bd_design
regenerate_bd_layout

# Generate HDL wrapper
make_wrapper -files [get_files $project_dir/$project_name.srcs/sources_1/bd/design_1/design_1.bd] -top
add_files -norecurse $project_dir/$project_name.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

# =============================================================================
# Step 8: Synthesis
# =============================================================================
puts "============================================"
puts "  Step 8: Running Synthesis"
puts "============================================"

launch_runs synth_1 -jobs 4
wait_on_run synth_1

# Check synthesis status
if {[get_property STATUS [get_runs synth_1]] != "synth_design Complete!"} {
    puts "ERROR: Synthesis failed!"
    # Continue anyway to generate reports
}

# =============================================================================
# Step 9: Implementation
# =============================================================================
puts "============================================"
puts "  Step 9: Running Implementation"
puts "============================================"

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

# =============================================================================
# Step 10: Generate Reports & Export
# =============================================================================
puts "============================================"
puts "  Step 10: Generating Reports"
puts "============================================"

file mkdir $output_dir

# Open implemented design for reports
open_run impl_1

# Utilization report
report_utilization -file $output_dir/utilization_report.txt
puts "Utilization report saved to $output_dir/utilization_report.txt"

# Timing report
report_timing_summary -file $output_dir/timing_report.txt
puts "Timing report saved to $output_dir/timing_report.txt"

# Power report
report_power -file $output_dir/power_report.txt
puts "Power report saved to $output_dir/power_report.txt"

# Copy bitstream
file copy -force \
    $project_dir/$project_name.runs/impl_1/design_1_wrapper.bit \
    $output_dir/cnn_accel.bit
puts "Bitstream copied to $output_dir/cnn_accel.bit"

# Export hardware (XSA) - needed for Vitis/PYNQ
write_hw_platform -fixed -include_bit -force -file $output_dir/cnn_accel.xsa
puts "Hardware platform exported to $output_dir/cnn_accel.xsa"

# Copy HWH file for PYNQ (from block design)
set hwh_file [glob -nocomplain $project_dir/$project_name.gen/sources_1/bd/design_1/hw_handoff/*.hwh]
if {$hwh_file ne ""} {
    file copy -force $hwh_file $output_dir/cnn_accel.hwh
    puts "HWH file copied to $output_dir/cnn_accel.hwh"
} else {
    puts "WARNING: HWH file not found. PYNQ overlay may not work without it."
}

puts ""
puts "============================================"
puts "  BUILD COMPLETE"
puts "============================================"
puts "  Bitstream: $output_dir/cnn_accel.bit"
puts "  HWH file:  $output_dir/cnn_accel.hwh"
puts "  XSA file:  $output_dir/cnn_accel.xsa"
puts "============================================"
puts ""
puts "To deploy on PYNQ Z2:"
puts "  1. Copy cnn_accel.bit and cnn_accel.hwh to PYNQ board"
puts "  2. Place both files in the same directory"
puts "  3. Load overlay: from pynq import Overlay; ol = Overlay('cnn_accel.bit')"
puts "============================================"
