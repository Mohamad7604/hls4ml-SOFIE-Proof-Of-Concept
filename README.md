# CERN-HSF GSoC 2026: hls4ml to SOFIE Integration Readiness

This repository contains a proof-of-concept implementation of a Machine Learning inference pipeline targeting FPGA architectures. It serves as a technical demonstration for the **"Integrating hls4ml with SOFIE"** project.

## Technical Workflow
1. **Model Training:** Implemented a binary classifier for synthetic High-Energy Physics (HEP) data using TensorFlow/Keras.
2. **HLS Conversion:** Utilized `hls4ml` to translate the neural network into High-Level Synthesis (HLS) C++ code.
3. **Verification:** Validated numerical consistency between the Python-based inference and the generated C++ software simulation.

## Technical Skills Demonstrated
* **Languages:** Python, C++
* **Frameworks:** TensorFlow, Keras, hls4ml
