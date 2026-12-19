// Controlador PID discreto com saida limitada e protecao contra windup.
#pragma once

namespace bancada {

struct Pid {
  float kp = 0.0f;
  float ki = 0.0f;
  float kd = 0.0f;
  float out_min = -1.0f;
  float out_max = 1.0f;

  float integral = 0.0f;  // ja multiplicada por ki (mesma unidade da saida)
  float prev_error = 0.0f;
  bool has_prev = false;

  void reset();
  // Um passo. `error` = referencia - medida; `dt` em segundos; `feedforward` e
  // somado antes do limite. Devolve a saida ja limitada.
  float step(float error, float dt, float feedforward = 0.0f);
};

}  // namespace bancada
