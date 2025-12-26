clear all; close all; clc;

% Параметры системы Чуа
dt = 0.01;
T = 20;
t = 0:dt:T;

alpha = 15.6;
beta  = 25.58;
gamma = 0.5;
m0    = -1.143;
m1    = -0.714;


f = @(x) (m1 * x + 0.5*(m0 - m1) * (abs(x + 1) - abs(x - 1)));


% Определение системы Чуа
Chua = @(t,x)([
    -alpha*(x(1) - x(2)) - alpha * f(x(1));   % x
     x(3) - (x(2) - x(1));                    % y
    -beta * x(2) - gamma * x(3)               % z
]);

ode_options = odeset('RelTol', 1e-6, 'AbsTol', 1e-6);

% Сбор данных для обучения
input = [];
output = [];

figure(1); hold on
for j = 1:50
    x0 = 0.5 * (rand(3,1) - 0.5);
    [t_sol, y] = ode45(Chua, t, x0, ode_options);
        
    input = [input; y(1:end-1, :)];
    output = [output; y(2:end, :)];
    plot3(y(:,1), y(:,2), y(:,3));          %траектории
    plot3(x0(1), x0(2), x0(3), 'ro');       %точки страта
end
grid on; view(-23,18);
title('Сгенерированные траектории Чуа');

% Точка равновесия
plot3(0, 0, 0, 'ko', 'MarkerSize', 12, 'MarkerFaceColor', 'r');

% Создание и обучение нейросети
net = feedforwardnet([10 10 10]);
net.layers{1}.transferFcn = 'logsig';
net.layers{2}.transferFcn = 'radbas';
net.layers{3}.transferFcn = 'purelin';

net = train(net, input', output');
save('trained_chua_net.mat','net');

%% Тестирование сети
figure(2); hold on
x0 = 0.5 * (rand(3,1) - 0.5);
[t_sol, y] = ode45(Chua, t, x0, ode_options);

plot3(y(:,1), y(:,2), y(:,3), 'LineWidth', 2);
plot3(x0(1), x0(2), x0(3), 'ro', 'LineWidth', 2);
grid on; title('Сравнение настоящей и предсказанной траекторий (Чуа)');

% Предсказанная траектория
ynn = zeros(length(t), 3);
ynn(1,:) = x0';

for jj = 2:length(t)
    y0 = net(x0(:));
    ynn(jj,:) = y0';
    x0 = y0;
end

plot3(ynn(:,1), ynn(:,2), ynn(:,3), ':', 'LineWidth', 2);
legend('Chua real','Start','NN predicted');

%% Сравнение компонент по времени
figure(3);
subplot(3,2,1), plot(t, y(:,1), t, ynn(:,1), 'LineWidth', 2); title('x(t)');
subplot(3,2,3), plot(t, y(:,2), t, ynn(:,2), 'LineWidth', 2); title('y(t)');
subplot(3,2,5), plot(t, y(:,3), t, ynn(:,3), 'LineWidth', 2); title('z(t)');

subplot(3,2,2), plot(t, y(:,1), t, ynn(:,1), 'LineWidth', 2);
subplot(3,2,4), plot(t, y(:,2), t, ynn(:,2), 'LineWidth', 2);
subplot(3,2,6), plot(t, y(:,3), t, ynn(:,3), 'LineWidth', 2);

for i = 1:6
    subplot(3,2,i), set(gca, 'FontSize', 14, 'XLim', [0 8]);
end

legend('Real','NN');


figure(4); hold on;
title('Сгенерированные траектории Чуа (нейросетью)');

T_long = 20;                   % Длинная траектория
t_long = 0:dt:T_long;

% Генерируем много траекторий нейросетью
for j = 1:50
    % Случайная начальная точка
    x0_nn = 0.5 * (rand(3,1) - 0.5);
    
    % Массив для траектории
    y_nn = zeros(length(t_long), 3);
    y_nn(1,:) = x0_nn';
    x_current = x0_nn(:);
    
    % Итеративно предсказываем нейросетью
    for k = 2:length(t_long)
        x_next = net(x_current);
        y_nn(k,:) = x_next';
        x_current = x_next;
    end
    
    % Рисуем траекторию
    plot3(y_nn(:,1), y_nn(:,2), y_nn(:,3), 'LineWidth', 0.5);
end

% Отметим точки равновесия
plot3(0, 0, 0, 'ko', 'MarkerSize', 12, 'MarkerFaceColor', 'r');

grid on; view(-23, 18);
xlabel('x'); ylabel('y'); zlabel('z');
