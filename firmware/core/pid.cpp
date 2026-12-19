#include "pid.h"

namespace bancada {

void Pid::reset() {
  integral = 0.0f;
  prev_error = 0.0f;
  has_prev = false;
}

// PID na forma paralela, discretizado por Euler para tras:
//   u[k] = ff + kp * e[k] + I[k] + kd * (e[k] - e[k-1]) / dt
//   I[k] = I[k-1] + ki * e[k] * dt
// Origem: Astrom e Hagglund, "Advanced PID Control" (ISA, 2006), cap. 3 (forma do
// algoritmo) e secao 3.5 (windup do integrador). A protecao usada e a integracao
// condicional: quando a saida satura e o erro empurra para mais saturacao, o
// integrador nao anda.
float Pid::step(float error, float dt, float feedforward) {
  float derivative = 0.0f;
  if (has_prev && dt > 0.0f) derivative = (error - prev_error) / dt;
  prev_error = error;
  has_prev = true;

  float candidate = integral + ki * error * dt;
  float output = feedforward + kp * error + candidate + kd * derivative;
  if (output > out_max) {
    if (error < 0.0f) integral = candidate;  // erro tira da saturacao: integra
    return out_max;
  }
  if (output < out_min) {
    if (error > 0.0f) integral = candidate;
    return out_min;
  }
  integral = candidate;
  return output;
}

}  // namespace bancada
