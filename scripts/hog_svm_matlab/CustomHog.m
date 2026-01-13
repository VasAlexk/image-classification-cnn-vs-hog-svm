

function featureVector = myHOG(img)
    % Είσοδος: img (εικόνα 28x28 τύπου double ή uint8)
    % Έξοδος: featureVector (τελικό HOG διάνυσμα)

    img = im2double(img);
    cellSize = 8;
    blockSize = 2;  % blocks of 2x2 cells
    binCount = 9;
    angleUnit = 180 / binCount;

    % Βήμα 1: Υπολογισμός Gx, Gy (με Sobel φίλτρα)
    sobelX = [-1 0 1; -2 0 2; -1 0 1];
    sobelY = sobelX';

    Gx = conv2(img, sobelX, 'same');
    Gy = conv2(img, sobelY, 'same');

    % Βήμα 2: Μέτρο και Κατεύθυνση
    magnitude = sqrt(Gx.^2 + Gy.^2);
    angle = atan2d(Gy, Gx);
    angle(angle < 0) = angle(angle < 0) + 180;  % περιορισμός [0,180)

    % Βήμα 3: HOG per Cell (8x8)
    [height, width] = size(img);
    cellX = floor(width / cellSize);
    cellY = floor(height / cellSize);
    hogCell = zeros(cellY, cellX, binCount);

    for i = 0:cellY-1
        for j = 0:cellX-1
            mag_patch = magnitude(i*cellSize+1:(i+1)*cellSize, j*cellSize+1:(j+1)*cellSize);
            ang_patch = angle(i*cellSize+1:(i+1)*cellSize, j*cellSize+1:(j+1)*cellSize);

            hist = zeros(1, binCount);
            for y = 1:cellSize
                for x = 1:cellSize
                    mag = mag_patch(y,x);
                    ang = ang_patch(y,x);
                    bin = floor(ang / angleUnit) + 1;
                    if bin > binCount
                        bin = binCount;
                    end
                    hist(bin) = hist(bin) + mag;
                end
            end
            hogCell(i+1, j+1, :) = hist;
        end
    end

    % Βήμα 4: Κανονικοποίηση σε Blocks (2x2 cells -> 16x16 pixels)
    blocksY = cellY - blockSize + 1;
    blocksX = cellX - blockSize + 1;
    featureVector = [];

    for i = 1:blocksY
        for j = 1:blocksX
            block = hogCell(i:i+1, j:j+1, :);
            blockVector = reshape(block, 1, []);
            blockNorm = blockVector / sqrt(norm(blockVector)^2 + 1e-6);  % Avoid division by 0
            featureVector = [featureVector, blockNorm];
        end
    end
end
