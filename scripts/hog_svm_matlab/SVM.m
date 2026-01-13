clc; clear; close all;

% 1. Φόρτωση MNIST από MATLAB toolbox
digitDatasetPath = fullfile(matlabroot, 'toolbox', 'nnet', 'nndemos', ...
    'nndatasets', 'DigitDataset');
imds = imageDatastore(digitDatasetPath, ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Διαχωρισμός σε training/test
[imdsTrain, imdsTest] = splitEachLabel(imds, 300, 'randomized');

% 2. Υπολογισμός HOG Χαρακτηριστικών για κάθε εικόνα
cellSize = [14 14];

% Mέγεθος των HOG features 
imgExample = readimage(imdsTrain, 1);
imgExample = imresize(imgExample, [28 28]);
[featuresExample, ~] = extractHOGFeatures(imgExample, 'CellSize', cellSize);
featureLength = length(featuresExample);

% Εκπαίδευση
numTrain = numel(imdsTrain.Files);
trainingFeatures = zeros(numTrain, featureLength);
trainingLabels = categorical.empty(numTrain, 0); 

for i = 1:numTrain
    img = readimage(imdsTrain, i);
    img = imresize(img, [28 28]);
    features = extractHOGFeatures(img, 'CellSize', cellSize);
    trainingFeatures(i, :) = features;
    trainingLabels(i, 1) = imdsTrain.Labels(i);
end

% 3. Εκπαίδευση SVM
classifier = fitcecoc(trainingFeatures, trainingLabels);

% Έλεγχος
numTest = numel(imdsTest.Files);
testFeatures = zeros(numTest, featureLength);
testLabels = categorical.empty(numTest, 0);

for i = 1:numTest
    img = readimage(imdsTest, i);
    img = imresize(img, [28 28]);
    features = extractHOGFeatures(img, 'CellSize', cellSize);
    testFeatures(i, :) = features;
    testLabels(i, 1) = imdsTest.Labels(i);
end

% Πρόβλεψη
predictedLabels = predict(classifier, testFeatures);

% 5. Ακρίβεια
accuracy = mean(predictedLabels == testLabels);
fprintf('Accuracy: %.2f%%\n', accuracy * 100);

% 6. Confusion Matrix
figure;
cm = confusionmat(testLabels, predictedLabels);
confusionchart(cm);
title('Confusion Matrix HOG + SVM');

countEachLabel(imdsTrain)
countEachLabel(imdsTest)

% Ενδεικτικά αποτελέσματα κατηγοριοποίησης για το σύνολο των δεδομένων ελέγχου

% Αριθμός παραδειγμάτων προς εμφάνιση
numExamples = 10;

% Επιλογή τυχαίων δειγμάτων
idx = randperm(numTest, numExamples);

figure;
for i = 1:numExamples
    subplot(2, 5, i);
    img = readimage(imdsTest, idx(i));
    imshow(img);
    
    trueLabel = testLabels(idx(i));
    predictedLabel = predictedLabels(idx(i));
    
    % Αν η πρόβλεψη είναι σωστή, πράσινο κείμενο - αλλιώς κόκκινο
    if predictedLabel == trueLabel
        color = 'g';
    else
        color = 'r';
    end
    
    titleText = sprintf('True: %s\nPred: %s', string(trueLabel), string(predictedLabel));
    title(titleText, 'Color', color, 'FontSize', 10);
end
sgtitle('Ενδεικτικά Αποτελέσματα Κατηγοριοποίησης (Test Set)');

% Εμφάνιση λανθασμένων αποτελεσμάτων 
wrongIdx = find(predictedLabels ~= testLabels);
numExamples = min(10, numel(wrongIdx));
idx = randsample(wrongIdx, numExamples);

figure;
for i = 1:numExamples
    subplot(2, 5, i);
    img = readimage(imdsTest, idx(i));
    imshow(img);

    trueLabel = testLabels(idx(i));
    predictedLabel = predictedLabels(idx(i));

    titleText = sprintf('True: %s\nPred: %s', string(trueLabel), string(predictedLabel));
    title(titleText, 'Color', 'r', 'FontSize', 10); % κόκκινο γιατί είναι λάθος
end
sgtitle('Λανθασμένες Προβλέψεις');
