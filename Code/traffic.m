%% NGSIM Traffic Data Analysis for Trajectory Prediction
% Project: Traffic Data Analysis for Modeling and Prediction
% Dataset: NGSIM US-101 Vehicle Trajectories
% Author: [Your Name]
% Date: October 2025

clear all; close all; clc;

%% Step 1: Load and Preprocess Data
fprintf('Step 1: Loading NGSIM trajectory data...\n');

% Load the trajectory data
% Make sure 'trajectories-0750am-0805am.txt' is in your MATLAB path
filename = 'trajectories-0750am-0805am.txt';
data = readmatrix(filename);

% Assign column names based on NGSIM data dictionary
vehicleID = data(:,1);
frameID = data(:,2);
totalFrames = data(:,3);
globalTime = data(:,4);
localX = data(:,5);
localY = data(:,6);
globalX = data(:,7);
globalY = data(:,8);
vehicleLength = data(:,9);
vehicleWidth = data(:,10);
vehicleClass = data(:,11);
velocity = data(:,12);
acceleration = data(:,13);
laneID = data(:,14);
precedingVeh = data(:,15);
followingVeh = data(:,16);
spacing = data(:,17);
headway = data(:,18);

fprintf('Data loaded successfully!\n');
fprintf('Total data points: %d\n', length(vehicleID));
fprintf('Unique vehicles: %d\n', length(unique(vehicleID)));

%% Step 2: Data Exploration and Statistics
fprintf('\nStep 2: Exploring data statistics...\n');

% Basic statistics
fprintf('\n--- Vehicle Statistics ---\n');
fprintf('Vehicle Classes: 1=Motorcycle, 2=Auto, 3=Truck\n');
for i = 1:3
    count = sum(vehicleClass == i);
    fprintf('Class %d: %d observations (%.2f%%)\n', i, count, 100*count/length(vehicleClass));
end

fprintf('\n--- Velocity Statistics ---\n');
fprintf('Mean velocity: %.2f ft/s (%.2f mph)\n', mean(velocity), mean(velocity)*0.681818);
fprintf('Max velocity: %.2f ft/s (%.2f mph)\n', max(velocity), max(velocity)*0.681818);
fprintf('Min velocity: %.2f ft/s (%.2f mph)\n', min(velocity), min(velocity)*0.681818);
fprintf('Std velocity: %.2f ft/s\n', std(velocity));

fprintf('\n--- Acceleration Statistics ---\n');
fprintf('Mean acceleration: %.2f ft/s²\n', mean(acceleration));
fprintf('Max acceleration: %.2f ft/s²\n', max(acceleration));
fprintf('Min acceleration: %.2f ft/s²\n', min(acceleration));

%% Step 3: Data Visualization
fprintf('\nStep 3: Creating visualizations...\n');

% Figure 1: Vehicle Trajectories
figure('Position', [100 100 1200 400]);
subplot(1,2,1);
uniqueVehicles = unique(vehicleID);
numVehiclesToPlot = min(50, length(uniqueVehicles)); % Plot first 50 vehicles
for i = 1:numVehiclesToPlot
    vehID = uniqueVehicles(i);
    idx = vehicleID == vehID;
    plot(localY(idx), localX(idx), 'LineWidth', 1);
    hold on;
end
xlabel('Longitudinal Position (feet)');
ylabel('Lateral Position (feet)');
title('Vehicle Trajectories (Sample of 50 vehicles)');
grid on;
hold off;

% Figure 2: Velocity Distribution
subplot(1,2,2);
histogram(velocity*0.681818, 50, 'FaceColor', [0.2 0.6 0.8]);
xlabel('Velocity (mph)');
ylabel('Frequency');
title('Distribution of Vehicle Velocities');
grid on;

% Figure 3: Lane Distribution
figure('Position', [100 600 800 400]);
subplot(1,2,1);
histogram(laneID, 'FaceColor', [0.8 0.4 0.2]);
xlabel('Lane ID');
ylabel('Number of Observations');
title('Distribution of Vehicles Across Lanes');
grid on;

% Figure 4: Acceleration vs Velocity
subplot(1,2,2);
scatter(velocity*0.681818, acceleration, 10, 'filled', 'MarkerFaceAlpha', 0.3);
xlabel('Velocity (mph)');
ylabel('Acceleration (ft/s²)');
title('Acceleration vs Velocity');
grid on;

%% Step 4: Prepare Data for LSTM Trajectory Prediction
fprintf('\nStep 4: Preparing data for LSTM network...\n');

% Select vehicles with sufficient trajectory length
minTrajectoryLength = 50; % Minimum 5 seconds of data
validVehicles = [];
for vehID = uniqueVehicles'
    if sum(vehicleID == vehID) >= minTrajectoryLength
        validVehicles = [validVehicles; vehID];
    end
end

fprintf('Vehicles with sufficient trajectory length: %d\n', length(validVehicles));

% OPTIMIZATION: Use only a subset of vehicles to reduce training time
maxVehiclesToUse = 300; % Increased for better performance
if length(validVehicles) > maxVehiclesToUse
    rng(42);
    selectedIdx = randperm(length(validVehicles), maxVehiclesToUse);
    validVehicles = validVehicles(selectedIdx);
    fprintf('Using subset of %d vehicles for faster training\n', maxVehiclesToUse);
end

% Create sequences for LSTM
sequenceLength = 30; % Use 3 seconds of history
predictionHorizon = 1; % Predict next time step (0.1 second ahead)

% OPTIMIZATION: Sample sequences instead of using all
samplingRate = 3; % Reduced from 5 for more training data

inputSequences = {};
targetSequences = {};

for i = 1:length(validVehicles)
    vehID = validVehicles(i);
    idx = find(vehicleID == vehID);
    
    % Extract features for this vehicle
    vehLocalX = localX(idx);
    vehLocalY = localY(idx);
    vehVelocity = velocity(idx);
    vehAcceleration = acceleration(idx);
    vehLane = laneID(idx);
    
    % Create sequences with sampling
    numSequences = length(vehLocalX) - sequenceLength;
    
    for j = 1:samplingRate:numSequences  % Sample every Nth sequence
        % Input: [localX, localY, velocity, acceleration, lane] for sequenceLength timesteps
        inputSeq = [vehLocalX(j:j+sequenceLength-1), ...
                    vehLocalY(j:j+sequenceLength-1), ...
                    vehVelocity(j:j+sequenceLength-1), ...
                    vehAcceleration(j:j+sequenceLength-1), ...
                    vehLane(j:j+sequenceLength-1)]';
        
        % Target: next positions [localX, localY] for SAME sequence length
        % Shift by 1 timestep - predicting one step ahead at each point
        targetSeq = [vehLocalX(j+1:j+sequenceLength), ...
                     vehLocalY(j+1:j+sequenceLength)]';
        
        inputSequences{end+1} = inputSeq;
        targetSequences{end+1} = targetSeq;
    end
end

fprintf('Total sequences created: %d (sampled for efficiency)\n', length(inputSequences));

%% Step 5: Split Data into Training and Testing
fprintf('\nStep 5: Splitting data into training and testing sets...\n');

numSequences = length(inputSequences);
trainRatio = 0.8;
numTrain = floor(trainRatio * numSequences);

% Randomly shuffle indices
rng(42); % For reproducibility
shuffledIdx = randperm(numSequences);

trainIdx = shuffledIdx(1:numTrain);
testIdx = shuffledIdx(numTrain+1:end);

XTrain = inputSequences(trainIdx);
YTrain = targetSequences(trainIdx);
XTest = inputSequences(testIdx);
YTest = targetSequences(testIdx);

fprintf('Training sequences: %d\n', length(XTrain));
fprintf('Testing sequences: %d\n', length(XTest));

%% Step 6: Define LSTM Network Architecture
fprintf('\nStep 6: Defining LSTM network architecture...\n');

numFeatures = size(XTrain{1}, 1);
numResponses = size(YTrain{1}, 1);
numHiddenUnits = 100;  % Increased for better learning capacity

layers = [ ...
    sequenceInputLayer(numFeatures)
    lstmLayer(numHiddenUnits, 'OutputMode', 'sequence')
    dropoutLayer(0.2)
    lstmLayer(50, 'OutputMode', 'sequence')  % Added second LSTM layer
    dropoutLayer(0.2)
    fullyConnectedLayer(numResponses)
    regressionLayer];

% Training options - BALANCED for speed and accuracy
options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...           % Increased from 30
    'MiniBatchSize', 128, ...      
    'InitialLearnRate', 0.005, ...  % Reduced for more stable learning
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 15, ...
    'GradientThreshold', 1, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XTest, YTest}, ...
    'ValidationFrequency', 100, ... 
    'Plots', 'training-progress', ...
    'Verbose', false, ...
    'ExecutionEnvironment', 'auto'); % Use GPU if available

%% Step 7: Train LSTM Network
fprintf('\nStep 7: Training LSTM network...\n');
fprintf('This may take several minutes...\n');

net = trainNetwork(XTrain, YTrain, layers, options);

fprintf('Training completed!\n');

%% Step 8: Evaluate Model Performance
fprintf('\nStep 8: Evaluating model performance...\n');

% Predict on test data
YPred = predict(net, XTest);

% Calculate metrics (RMSE for position prediction)
rmseX = 0;
rmseY = 0;
numTestSeq = length(XTest);

for i = 1:numTestSeq
    predPos = YPred{i};
    truePos = YTest{i};
    
    rmseX = rmseX + sqrt(mean((predPos(1,:) - truePos(1,:)).^2));
    rmseY = rmseY + sqrt(mean((predPos(2,:) - truePos(2,:)).^2));
end

rmseX = rmseX / numTestSeq;
rmseY = rmseY / numTestSeq;

fprintf('\n--- Prediction Performance ---\n');
fprintf('RMSE for Lateral Position (X): %.4f feet\n', rmseX);
fprintf('RMSE for Longitudinal Position (Y): %.4f feet\n', rmseY);
fprintf('Overall Position RMSE: %.4f feet\n', sqrt(rmseX^2 + rmseY^2));

%% Step 9: Visualize Predictions
fprintf('\nStep 9: Visualizing predictions...\n');

% Plot sample predictions - now we predict multiple future steps
figure('Position', [100 100 1200 800]);
numSamplesToPlot = 4;

for i = 1:numSamplesToPlot
    subplot(2, 2, i);
    
    % Get random test sample
    sampleIdx = randi(length(XTest));
    
    inputSeq = XTest{sampleIdx};
    trueSeq = YTest{sampleIdx};
    predSeq = YPred{sampleIdx};
    
    % Plot input trajectory (first half)
    halfPoint = floor(size(inputSeq, 2) / 2);
    plot(inputSeq(2,1:halfPoint), inputSeq(1,1:halfPoint), 'b-o', 'LineWidth', 2, 'MarkerSize', 4);
    hold on;
    
    % Plot recent input (second half)
    plot(inputSeq(2,halfPoint:end), inputSeq(1,halfPoint:end), 'c-o', 'LineWidth', 2, 'MarkerSize', 4);
    
    % Plot true future trajectory (using last 10 points)
    plot(trueSeq(2,end-9:end), trueSeq(1,end-9:end), 'g-s', 'LineWidth', 2, 'MarkerSize', 6);
    
    % Plot predicted trajectory (using last 10 points)
    plot(predSeq(2,end-9:end), predSeq(1,end-9:end), 'r--d', 'LineWidth', 2, 'MarkerSize', 6);
    
    xlabel('Longitudinal Position (feet)');
    ylabel('Lateral Position (feet)');
    title(sprintf('Sample %d: Trajectory Prediction', i));
    legend('Input (early)', 'Input (recent)', 'Ground Truth', 'Predicted', 'Location', 'best');
    grid on;
    hold off;
end

%% Step 10: Advanced Analysis - Clustering Driving Behaviors
fprintf('\nStep 10: Clustering driving behaviors...\n');

% Extract features for clustering
clusterFeatures = [];
clusterVehicleIDs = [];

for i = 1:length(validVehicles)
    vehID = validVehicles(i);
    idx = find(vehicleID == vehID);
    
    % Calculate aggregate features
    avgVelocity = mean(velocity(idx));
    stdVelocity = std(velocity(idx));
    avgAcceleration = mean(acceleration(idx));
    stdAcceleration = std(acceleration(idx));
    maxAcceleration = max(acceleration(idx));
    minAcceleration = min(acceleration(idx));
    numLaneChanges = sum(diff(laneID(idx)) ~= 0);
    
    clusterFeatures = [clusterFeatures; avgVelocity, stdVelocity, ...
                       avgAcceleration, stdAcceleration, ...
                       maxAcceleration, minAcceleration, numLaneChanges];
    clusterVehicleIDs = [clusterVehicleIDs; vehID];
end

% Normalize features
normalizedFeatures = normalize(clusterFeatures);

% K-means clustering
numClusters = 4;
[clusterIdx, clusterCenters] = kmeans(normalizedFeatures, numClusters, ...
    'Distance', 'sqeuclidean', 'Replicates', 10);

fprintf('Clustering completed with %d clusters\n', numClusters);

% Visualize clusters
figure('Position', [100 100 1200 500]);

subplot(1,2,1);
gscatter(clusterFeatures(:,1)*0.681818, clusterFeatures(:,3), clusterIdx);
xlabel('Average Velocity (mph)');
ylabel('Average Acceleration (ft/s²)');
title('Driving Behavior Clusters');
legend('Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4');
grid on;

subplot(1,2,2);
gscatter(clusterFeatures(:,2)*0.681818, clusterFeatures(:,4), clusterIdx);
xlabel('Velocity Std Dev (mph)');
ylabel('Acceleration Std Dev (ft/s²)');
title('Driving Behavior Variability');
legend('Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4');
grid on;

%% Step 11: Interpret Clusters
fprintf('\n--- Cluster Interpretation ---\n');
for c = 1:numClusters
    clusterData = clusterFeatures(clusterIdx == c, :);
    fprintf('\nCluster %d (%d vehicles):\n', c, size(clusterData, 1));
    fprintf('  Avg Velocity: %.2f mph\n', mean(clusterData(:,1))*0.681818);
    fprintf('  Avg Acceleration: %.2f ft/s²\n', mean(clusterData(:,3)));
    fprintf('  Velocity Variability: %.2f mph\n', mean(clusterData(:,2))*0.681818);
    fprintf('  Avg Lane Changes: %.2f\n', mean(clusterData(:,7)));
    
    % Interpret driving style
    if mean(clusterData(:,1)) > 50 && mean(clusterData(:,4)) > 3
        style = 'Aggressive/Fast';
    elseif mean(clusterData(:,1)) < 30
        style = 'Cautious/Slow';
    elseif mean(clusterData(:,2)) < 5
        style = 'Steady/Consistent';
    else
        style = 'Variable/Adaptive';
    end
    fprintf('  Driving Style: %s\n', style);
end

%% Step 12: Summary and Results
fprintf('\n========================================\n');
fprintf('PROJECT SUMMARY\n');
fprintf('========================================\n');
fprintf('Dataset: NGSIM US-101 Vehicle Trajectories\n');
fprintf('Total vehicles analyzed: %d\n', length(validVehicles));
fprintf('LSTM Model Performance:\n');
fprintf('  - Position RMSE: %.2f feet\n', sqrt(rmseX^2 + rmseY^2));
fprintf('  - Prediction method: Sequence-to-sequence (1 step ahead)\n');
fprintf('  - Input sequence length: 3 seconds (30 frames)\n');
fprintf('Driving behavior clusters identified: %d\n', numClusters);
fprintf('\nAll analyses completed successfully!\n');
fprintf('========================================\n');

% Additional: Multi-step prediction demonstration
fprintf('\n--- Multi-step Prediction Example ---\n');
fprintf('Using trained model for iterative prediction...\n');

% Take one test sequence and predict multiple steps ahead
testSampleIdx = randi(length(XTest));
initialInput = XTest{testSampleIdx};

% Predict 10 steps ahead iteratively
numFutureSteps = 10;
currentInput = initialInput;
predictedTrajectory = zeros(2, numFutureSteps);

for step = 1:numFutureSteps
    % Predict next position
    nextPred = predict(net, {currentInput});
    predictedPos = nextPred{1}(:, end); % Get last prediction
    
    predictedTrajectory(:, step) = predictedPos;
    
    % Update input for next prediction (shift and append)
    if step < numFutureSteps
        % Create new input by shifting and adding predicted values
        newInput = [currentInput(:, 2:end), [predictedPos; currentInput(3:5, end)]];
        currentInput = newInput;
    end
end

% Visualize multi-step prediction
figure('Position', [100 100 800 600]);
plot(initialInput(2,:), initialInput(1,:), 'b-o', 'LineWidth', 2, 'MarkerSize', 6);
hold on;
plot(predictedTrajectory(2,:), predictedTrajectory(1,:), 'r--d', 'LineWidth', 2, 'MarkerSize', 6);
xlabel('Longitudinal Position (feet)');
ylabel('Lateral Position (feet)');
title('Multi-Step Trajectory Prediction (10 steps = 1 second)');
legend('Input Trajectory (3s)', 'Predicted Future (1s)', 'Location', 'best');
grid on;
hold off;

fprintf('Multi-step prediction visualization complete!\n');

%% Save Results--
fprintf('\nSaving results...\n');
save('ngsim_analysis_results.mat', 'net', 'clusterIdx', 'clusterCenters', ...
     'rmseX', 'rmseY', 'validVehicles');
fprintf('Results saved to ngsim_analysis_results.mat\n');

fprintf('\n*** Analysis Complete! ***\n');