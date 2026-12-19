// Protocolo de bytes entre o PC e o firmware. O mesmo em simulacao, em hardware in
// the loop e no robo de verdade. O espelho em Python e src/bancada/firmware/protocol.py.
//
// Quadro:  0xA5 | tipo | tamanho | carga (tamanho bytes) | crc8(tipo, tamanho, carga)
// Numeros em little-endian (x86 e ESP32 sao little-endian; os campos sao copiados
// byte a byte, sem depender de alinhamento).
#pragma once

#include <stdint.h>

namespace bancada {

constexpr uint8_t kSync = 0xA5;
constexpr int kMaxPayload = 96;
constexpr int kMaxFrame = kMaxPayload + 4;

enum MsgType : uint8_t {
  // PC -> firmware
  kMsgTarget = 0x01,      // modo u8, n u8, alvo f32 x n
  kMsgHilSensors = 0x02,  // seq u16, tempo_us u32, n u8, contagem i32 x n, adc u16 x kMaxAdc
  kMsgConfig = 0x03,      // ver Config em control.h (campos na ordem, sem enchimento)
  // firmware -> PC
  kMsgTelemetry = 0x81,     // tempo_us u32, modo u8, n u8, duty f32 x n, vel f32 x n, adc0 u16
  kMsgHilActuators = 0x82,  // seq u16, exec_us u32, n u8, duty f32 x n
};

// CRC-8 com polinomio 0x07, valor inicial 0 (CRC-8/SMBUS). Valor de conferencia:
// crc8("123456789") = 0xF4.
uint8_t crc8(const uint8_t* data, int length);

// Monta um quadro em `out` (kMaxFrame bytes). Devolve o tamanho total, ou 0 se a
// carga nao cabe.
int encode_frame(uint8_t type, const uint8_t* payload, int length, uint8_t* out);

// Leitores e escritores de campo, little-endian.
void put_u16(uint8_t* p, uint16_t v);
void put_u32(uint8_t* p, uint32_t v);
void put_f32(uint8_t* p, float v);
uint16_t get_u16(const uint8_t* p);
uint32_t get_u32(const uint8_t* p);
float get_f32(const uint8_t* p);

// Maquina de estados que acha quadros num fluxo de bytes. Quadro com CRC errado e
// descartado e contado. Sem memoria para reler: lixo que imite um cabecalho pode
// engolir o quadro seguinte; o proximo quadro inteiro e achado normalmente.
class FrameParser {
 public:
  // Devolve true quando `byte` fecha um quadro valido; type, length e payload valem
  // ate o proximo feed.
  bool feed(uint8_t byte);

  uint8_t type = 0;
  uint8_t length = 0;
  uint8_t payload[kMaxPayload] = {};
  uint32_t crc_errors = 0;

 private:
  enum State : uint8_t { kWaitSync, kWaitType, kWaitLength, kWaitPayload, kWaitCrc };
  State state_ = kWaitSync;
  uint8_t received_ = 0;
};

}  // namespace bancada
