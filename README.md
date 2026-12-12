# RE-DMG-PVF

This repository accompanies the paper [Probabilistic voltage forecasting of hydrogen fuel cells with a data-driven mean-guided model for performance assessment](https://www.sciencedirect.com/science/article/pii/S0960148126010670).

The paper introduces DMG-PVF for multi-step voltage forecasting in proton exchange membrane fuel cells (PEMFCs). An attention-based feature extraction module captures temporal dependencies and interactions across voltage series to learn a structured mean prior. This prior guides both forward noising and reverse generation in a conditional diffusion model, yielding forecast distributions and prediction intervals rather than point estimates alone. The paper evaluates the method on two real-world PEMFC datasets, FC1 and FC2.
