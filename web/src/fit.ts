// Encaixe pela interface. O navegador so propoe o par (ponto da peca solta e o
// ponto perto de onde ela foi solta); a conta e a compatibilidade sao do servidor
// (POST /api/fit), para nao haver duas implementacoes divergindo.
//
// Referenciais: as poses de corpo e de montagem do documento estao no referencial
// do robo. O pedido leva a pose da peca fixa (ou do corpo) como esta escrita, e a
// pose devolvida, no mesmo referencial, vira a pose da montagem nova.

import { api } from "./api";
import type { FitMemo } from "./state/store";
import type { BodyMountPoint, FitEnd, FitResult, Part, Pose, Robot } from "./types";
import { fineDeg, fineMm } from "./units";

// Onde encaixar: ponto `point` da montagem ou do corpo `owner`.
export interface FitTarget {
  kind: "mount" | "body";
  owner: string;
  point: string;
}

interface FixedSide {
  end: FitEnd;
  pose: Pose;
  body: string;
}

// A ponta fixa do pedido, ou null quando o alvo nao existe mais no documento.
function fixedSide(robot: Robot, bodyPoints: Record<string, BodyMountPoint[]>, target: FitTarget): FixedSide | null {
  if (target.kind === "mount") {
    const mount = (robot.mounts ?? []).find((m) => m.name === target.owner);
    if (!mount) return null;
    return { end: { part: mount.part, name: target.point }, pose: mount.pose ?? {}, body: mount.body };
  }
  const body = robot.bodies.find((b) => b.name === target.owner);
  const point = (bodyPoints[target.owner] ?? []).find((p) => p.info.name === target.point);
  if (!body || !point) return null;
  return { end: { point: point.point }, pose: body.pose ?? {}, body: body.name };
}

export function poseFromFit(result: FitResult): Pose {
  const pose = result.pose!;
  return { xyz: pose.xyz.map(fineMm), rpy: pose.rpy.map(fineDeg) };
}

export type FitOutcome =
  | { ok: true; pose: Pose; body: string; memo: FitMemo }
  | { ok: false; reason: string };

// Tenta cada ponto de fixacao da peca solta contra o alvo, na ordem em que a peca
// os declara; o primeiro que o servidor aceitar vale. Se nenhum servir, devolve o
// motivo de cada um.
export async function fitPart(
  robot: Robot,
  bodyPoints: Record<string, BodyMountPoint[]>,
  part: Part,
  target: FitTarget,
): Promise<FitOutcome> {
  const fixed = fixedSide(robot, bodyPoints, target);
  if (!fixed) return { ok: false, reason: "o ponto de destino não existe mais" };
  const points = part.geometry?.mounts ?? [];
  if (points.length === 0) return { ok: false, reason: `${part.model} não tem pontos de fixação` };
  const reasons: string[] = [];
  for (const point of points) {
    const result = await api.fit({ part: part.id, name: point.name }, fixed.end, fixed.pose, 0);
    if (result.ok && result.pose) {
      const pose = poseFromFit(result);
      return {
        ok: true,
        pose,
        body: fixed.body,
        memo: { moving: point.name, fixed: target, positions: result.positions, position: 0, pose: JSON.stringify(pose) },
      };
    }
    reasons.push(points.length > 1 ? `${point.name}: ${result.reason}` : result.reason);
  }
  return { ok: false, reason: reasons.join("; ") };
}

// O mesmo encaixe em outra posicao do circulo de furos.
export async function refit(
  robot: Robot,
  bodyPoints: Record<string, BodyMountPoint[]>,
  partId: string,
  memo: FitMemo,
  position: number,
): Promise<FitOutcome> {
  const fixed = fixedSide(robot, bodyPoints, memo.fixed);
  if (!fixed) return { ok: false, reason: "o ponto em que a peça estava encaixada não existe mais" };
  const result = await api.fit({ part: partId, name: memo.moving }, fixed.end, fixed.pose, position);
  if (!result.ok || !result.pose) return { ok: false, reason: result.reason };
  const pose = poseFromFit(result);
  return {
    ok: true,
    pose,
    body: fixed.body,
    memo: { ...memo, positions: result.positions, position, pose: JSON.stringify(pose) },
  };
}
