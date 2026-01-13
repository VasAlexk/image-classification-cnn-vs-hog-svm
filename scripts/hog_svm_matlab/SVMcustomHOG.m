% Προετοιμασία Δεδομένων
digitDatasetPath = fullfile(matlabroot, 'toolbox', 'nnet', 'nndemos', ...
    'nndatasets', 'DigitDataset');
imds = imageDatastore(digitDatasetPath, ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% 300 εικόνες ανά κλάση
[imdsTrain, imdsTest] = splitEachLabel(imds, 300, 'randomized');

% features και labels
numTrain = numel(imdsTrain.Files);
sampleImg = imresize(readimage(imdsTrain, 1), [28 28]);
sampleHOG = myHOG(sampleImg);

trainingFeatures = zeros(numTrain, numel(sampleHOG));
trainingLabels = categorical(zeros(numTrain, 1));

for i = 1:numTrain
    img = readimage(imdsTrain, i);
    img = imresize(img, [28 28]);
    hogVec = myHOG(img);
    trainingFeatures(i, :) = hogVec;
    trainingLabels(i, 1) = imdsTrain.Labels(i);
end

% Εκπαίδευση SVM 
classifier = fitcecoc(trainingFeatures, trainingLabels);

% test set
numTest = numel(imdsTest.Files);
testFeatures = zeros(numTest, numel(sampleHOG));
testLabels = categorical(zeros(numTest, 1));

for i = 1:numTest
    img = readimage(imdsTest, i);
    img = imresize(img, [28 28]);
    hogVec = myHOG(img);
    testFeatures(i, :) = hogVec;
    testLabels(i, 1) = imdsTest.Labels(i);
end

% Πρόβλεψη
predictedLabels = predict(classifier, testFeatures);

% Accuracy
accuracy = mean(predictedLabels == testLabels);
fprintf("Ακρίβεια SVM με custom HOG: %.2f%%\n", accuracy*100);

% Confusion Matrix
figure;
cm = confusionmat(testLabels, predictedLabels);
confusionchart(cm);
title('Confusion Matrix - Custom HOG + SVM');

% Συνάρτηση υπολογισμού HOG
function featureVector = myHOG(img)

    % Προεπεξεργασία εικόνας
    img = im2double(img);
    cellSize = 8;
    blockSize = 2; % 2x2 κελιά
    bins = 9;
    binSize = 180 / bins;

    % Κλίσεις με χρήση Sobel
    Gx = conv2(img, [-1 0 1; -2 0 2; -1 0 1], 'same');
    Gy = conv2(img, [-1 -2 -1; 0 0 0; 1 2 1], 'same');

    magnitude = hypot(Gx, Gy); 
    angle = mod(atan2d(Gy, Gx), 180); % Γωνία στο [0, 180)

    % Μέγεθος εικόνας και αριθμός κελιών
    [h, w] = size(img);
    nCellsY = floor(h / cellSize);
    nCellsX = floor(w / cellSize);

    % Ιστόγραμμα για κάθε κελί
    hogCells = zeros(nCellsY, nCellsX, bins);

    for y = 1:nCellsY
        for x = 1:nCellsX
            magBlock = magnitude((y-1)*cellSize+1:y*cellSize, (x-1)*cellSize+1:x*cellSize);
            angBlock = angle((y-1)*cellSize+1:y*cellSize, (x-1)*cellSize+1:x*cellSize);

            hist = zeros(1, bins);
            for i = 1:cellSize
                for j = 1:cellSize
                    mag = magBlock(i,j);
                    ang = angBlock(i,j);
                    bin = floor(ang / binSize) + 1;
                    if bin > bins, bin = bins; end
                    hist(bin) = hist(bin) + mag;
                end
            end
            hogCells(y,x,:) = hist;
        end
    end

    % blocks 2x2 και κανονικοποίηση
    blocksY = nCellsY - blockSize + 1;
    blocksX = nCellsX - blockSize + 1;
    featureVector = [];

    for y = 1:blocksY
        for x = 1:blocksX
            block = hogCells(y:y+1, x:x+1, :);
            blockVec = reshape(block, 1, []);
            blockVec = blockVec / (norm(blockVec) + 1e-6);
            featureVector = [featureVector, blockVec];
        end
    end
end
