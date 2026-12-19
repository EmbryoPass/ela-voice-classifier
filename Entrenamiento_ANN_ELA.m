clc; close all; clear all;

datos = dlmread('caracteristicas_ELA.csv', ',', 1, 1);
clase = datos(:, 1);
entrenamiento = datos(:, 2);
X = datos(:, 4:9);

% logaritmo natural a desv. F0 vocales, desv. F0 silabas y jitter

ela  = X(clase == 1 & entrenamiento == 1, :);
sano = X(clase == 0 & entrenamiento == 1, :);

%Variable para determinar el tamaño de nuestros vectores
Dt = 35;      % pacientes por clase
Nc = 6;       % numero de caracteristicas
ELA  = ela(1:Dt, 1:Nc);
Sano = sano(1:Dt, 1:Nc);

function A = softmax(Z)
  expZ = exp(Z - max(Z, [], 1));
  A = expZ ./ sum(expZ, 1);
end

%Normalización de datos de entrenamiento
datos = [ELA; Sano];
valMin = min(datos);
valMax = max(datos);

ymax = 1;
ymin = 0.1;

%y = (ymax-ymin)*(x-xmin)/(xmax-xmin) + ymin;
Dato_norm = ((ymax-ymin)*(datos-valMin))./(valMax-valMin) + ymin;

% Entradas para la red neuronal
input = Dato_norm';

% Targets (salidas deseadas)
T_ELA  = [ones(1, Dt); zeros(1, Dt)];
T_Sano = [zeros(1, Dt); ones(1, Dt)];
targets = [T_ELA, T_Sano];

% Hiperparámetros
num_inputs = size(input, 1);      % 6 caracteristicas
num_hidden = 5;                   % neuronas en la capa oculta
num_outputs = size(targets, 1);   % 2 salidas: ELA y Sano
learning_rate = 0.001
epochs = 400;
lambda = 0.01;                     % factor de regularizacion

% Inicialización de pesos y sesgos
W1 = randn(num_hidden, num_inputs);
W2 = randn(num_outputs, num_hidden);
b1 = randn(num_hidden, 1) * 0.1;
b2 = randn(num_outputs, 1) * 0.1;

% Entrenamiento de la red neuronal
for epoch = 1:epochs
  % Propagación hacia adelante
  Z1 = W1 * input + b1;     % Capa oculta (preactivación)
  A1 = tanh(Z1);            % Activación (tangente hiperbólica)
  Z2 = W2 * A1 + b2;        % Capa de salida (preactivación)
  A2 = softmax(Z2);         % Activación (softmax para clasificación)

  % Cálculo del error (entropía cruzada)
  loss = -sum(sum(targets .* log(A2))) / size(targets, 2);

  % Propagación hacia atrás (backpropagation)
  dZ2 = A2 - targets;
  dW2 = dZ2 * A1';
  db2 = sum(dZ2, 2);
  dA1 = W2' * dZ2;
  dZ1 = dA1 .* (1 - A1.^2);  % derivada de tanh
  dW1 = dZ1 * input';
  db1 = sum(dZ1, 2);

  % Actualización de pesos y sesgos
  W1 = W1 - learning_rate * (dW1 + lambda * W1);
  W2 = W2 - learning_rate * (dW2 + lambda * W2);
  b1 = b1 - learning_rate * db1;
  b2 = b2 - learning_rate * db2;

  % Mostrar la pérdida cada 50 épocas
  if mod(epoch, 50) == 0
    fprintf('Epoch %d, Loss: %.4f\n', epoch, loss);
  end
end

% Red creada
red.W1 = W1;
red.b1 = b1;
red.W2 = W2;
red.b2 = b2;
red.valMin = valMin;
red.valMax = valMax;
red.ymax = ymax;
red.ymin = ymin;
save('red_ELA.mat', 'red');

% Evaluación con los datos de ENTRENAMIENTO
A2 = softmax(W2 * tanh(W1 * input + b1) + b2);
[~, y_pred] = max(A2, [], 1);     % clases predichas
[~, y_real] = max(targets, [], 1); % clases reales

TP = sum(y_real == 1 & y_pred == 1);   % ELA bien detectados
FN = sum(y_real == 1 & y_pred == 2);   % ELA que dijo Sano
TN = sum(y_real == 2 & y_pred == 2);   % Sanos bien detectados
FP = sum(y_real == 2 & y_pred == 1);   % Sanos que dijo ELA

disp(' ');
disp('=== ENTRENAMIENTO ===');
disp('Matriz de confusion (filas = real ELA/Sano, columnas = predicho ELA/Sano):');
disp([TP FN; FP TN]);
precision = TP/(TP+FP);
recall    = TP/(FN+TP);
fprintf('Precision:     %.1f %%\n', precision*100);
fprintf('Exactitud:     %.1f %%\n', (TP+TN)/(TP+FP+FN+TN)*100);
fprintf('Exhaustividad: %.1f %%\n', recall*100);
fprintf('F1:            %.1f %%\n', 2*precision*recall/(precision+recall)*100);



%Carga de datos de evaluación (PRUEBA)
Test_ELA  = X(clase == 1 & entrenamiento == 0, 1:Nc);
Test_Sano = X(clase == 0 & entrenamiento == 0, 1:Nc);

%Normalización de datos de prueba (con el min y max de entrenamiento)
Norm_ELA_test  = ((ymax-ymin)*(Test_ELA  - valMin))./(valMax-valMin) + ymin;
Norm_Sano_test = ((ymax-ymin)*(Test_Sano - valMin))./(valMax-valMin) + ymin;

%Métricas de evaluación
TP = 0;
FP = 0;
TN = 0;
FN = 0;

%Evaluacion de la clase ELA
for i = 1:size(Norm_ELA_test, 1)
  Z1 = red.W1 * Norm_ELA_test(i,:)' + red.b1;
  A1 = tanh(Z1);
  Z2 = red.W2 * A1 + red.b2;
  A2 = softmax(Z2);
  if (A2(1) > A2(2))
    TP = TP + 1;
  else
    FN = FN + 1;
  endif
end

%Evaluacion de la clase Sano
for i = 1:size(Norm_Sano_test, 1)
  Z1 = red.W1 * Norm_Sano_test(i,:)' + red.b1;
  A1 = tanh(Z1);
  Z2 = red.W2 * A1 + red.b2;
  A2 = softmax(Z2);
  if (A2(2) > A2(1))
    TN = TN + 1;
  else
    FP = FP + 1;
  endif
end

disp(' ');
disp('=== PRUEBA ===');
disp('Matriz de confusion (filas = real ELA/Sano, columnas = predicho ELA/Sano):');
disp([TP FN; FP TN]);
precision = TP/(TP+FP);
recall    = TP/(FN+TP);
fprintf('Precision:     %.1f %%\n', precision*100);
fprintf('Exactitud:     %.1f %%\n', (TP+TN)/(TP+FP+FN+TN)*100);
fprintf('Exhaustividad: %.1f %%\n', recall*100);
fprintf('F1:            %.1f %%\n', 2*precision*recall/(precision+recall)*100);
