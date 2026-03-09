# 🚗 NGSIM Traffic Data Analysis & Trajectory Prediction

Analysis of real highway vehicle trajectory data using **LSTM** for position prediction and **K-Means** for driving behavior clustering.

---

## 📂 Dataset

**NGSIM US-101 Vehicle Trajectories** — `trajectories-0750am-0805am.txt`

Records vehicle positions, velocities, accelerations, and lane IDs captured at 10 frames/second on US Highway 101.

---

## 🛠️ Tools
`MATLAB` · `Deep Learning Toolbox` · `Statistics and Machine Learning Toolbox`

---

## 🔄 What the Code Does

| Step | Description |
|---|---|
| Data Loading | Parses 18-column NGSIM trajectory file |
| EDA | Velocity distribution, lane usage, acceleration vs velocity plots |
| LSTM Training | Sequence-to-sequence model predicting next vehicle position using 3s history |
| Evaluation | RMSE for lateral (X) and longitudinal (Y) position predictions |
| Clustering | K-Means (k=4) on driving features to identify behavior styles |
| Multi-step Prediction | Iterative 10-step (1 second) future trajectory prediction |

---

## 📊 Results

- **Position RMSE** — reported in feet for both X and Y axes
- **4 Driving Clusters** identified — Aggressive/Fast, Cautious/Slow, Steady/Consistent, Variable/Adaptive

---

## 🚀 How to Run

1. Unzip `trajectories-0750am-0805am.zip` into the project folder
2. Open `traffic.m` in MATLAB
3. Run the script — results and figures generate automatically
4. Model and cluster results saved to `ngsim_analysis_results.mat`

---

## 📁 Project Structure

```
traffic.m                          ← Main MATLAB script
trajectories-0750am-0805am.zip     ← NGSIM dataset
ngsim_analysis_results.mat         ← Saved model output (auto-generated)
Figure_1.png  → Vehicle Trajectories + Velocity Distribution
Figure_2.png  → Lane Distribution + Acceleration vs Velocity
Figure_3.png  → LSTM Training Progress
Figure_4.png  → Sample Trajectory Predictions (4 vehicles)
Figure_5.png  → Driving Behavior Clusters
Figure_6.png  → Multi-Step Prediction Visualization
```
