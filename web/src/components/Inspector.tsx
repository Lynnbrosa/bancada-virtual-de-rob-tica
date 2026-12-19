// Inspetor: os campos do item selecionado. Cada confirmacao vira uma operacao.

import { endpointOptions } from "../categories";
import type { Entity, Op, Path } from "../state/ops";
import { useStore } from "../state/store";
import type { Body, Geometry, Joint, Mount, Pose, Robot, Wire } from "../types";
import { FieldRow, Panel, SelectRow, VecRow } from "./ui";

const ZERO_MM = ["0 mm", "0 mm", "0 mm"];
const ZERO_DEG = ["0 deg", "0 deg", "0 deg"];

const SHAPES: Record<Exclude<Geometry["shape"], "solido">, { label: string; initial: Geometry }> = {
  box: { label: "Caixa", initial: { shape: "box", size: ["50 mm", "50 mm", "50 mm"] } },
  cylinder: { label: "Cilindro", initial: { shape: "cylinder", radius: "25 mm", length: "20 mm" } },
  sphere: { label: "Esfera", initial: { shape: "sphere", radius: "25 mm" } },
  mesh: { label: "Malha", initial: { shape: "mesh", file: "", file_unit: "mm" } },
};
const JOINT_TYPES = [
  { value: "fixed", label: "Fixa" },
  { value: "hinge", label: "Rotação (hinge)" },
  { value: "slide", label: "Deslizante (slide)" },
  { value: "ball", label: "Esférica (ball)" },
  { value: "free", label: "Livre (free)" },
];

// Campo opcional vazio apaga a chave em vez de mandar texto vazio.
const optional = (text: string) => (text.trim() === "" ? undefined : text);

export function Inspector() {
  const { state, dispatch } = useStore();
  const robot = state.doc?.robot;
  const sel = state.selection;
  if (!robot) {
    return (
      <Panel title="Inspetor" testId="inspector">
        <p className="muted">Abra um projeto de exemplo, crie um robô de rodas ou importe um arquivo.</p>
      </Panel>
    );
  }

  const set = (entity: Entity, name: string, path: Path, value: unknown, label: string) =>
    dispatch({ type: "edit", label, ops: [{ op: "set", entity, name, path, value } as Op] });

  const poseRows = (entity: "body" | "joint" | "mount", name: string, pose: Pose | undefined) => (
    <>
      <VecRow
        label="Posição"
        testId="field-pose-xyz"
        values={pose?.xyz ?? ZERO_MM}
        onCommit={(v) => set(entity, name, ["pose", "xyz"], v, `mover ${name}`)}
      />
      <VecRow
        label="Rotação (rpy)"
        testId="field-pose-rpy"
        values={pose?.rpy ?? ZERO_DEG}
        onCommit={(v) => set(entity, name, ["pose", "rpy"], v, `girar ${name}`)}
      />
    </>
  );

  const nameRow = (entity: "body" | "joint" | "mount", name: string, taken: string[]) => (
    <FieldRow
      label="Nome"
      value={name}
      mono={false}
      testId="field-name"
      onCommit={(text) => {
        const to = text.trim();
        if (!to || to.includes(".") || taken.includes(to)) {
          dispatch({
            type: "notice",
            errors: [{ where: "nome", message: `"${text}" não serve: o nome não pode ser vazio, repetido nem ter ponto` }],
          });
          return;
        }
        dispatch({
          type: "edit",
          label: `renomear ${name}`,
          ops: [{ op: "rename", entity, name, to }],
          select: { kind: entity, name: to },
        });
      }}
    />
  );

  if (!sel) return <RobotInspector robot={robot} />;

  if (sel.kind === "body") {
    const body = robot.bodies.find((b) => b.name === sel.name) as Body | undefined;
    if (!body) return null;
    const g = body.geometry;
    return (
      <Panel title={`Corpo ${body.name}`} testId="inspector">
        {nameRow("body", body.name, robot.bodies.map((b) => b.name))}
        <FieldRow
          label="Massa"
          value={body.mass ?? ""}
          placeholder="ex.: 600 g"
          testId="field-mass"
          onCommit={(text) => set("body", body.name, ["mass"], optional(text), `massa de ${body.name}`)}
        />
        <FieldRow
          label="Material"
          value={body.material ?? ""}
          placeholder="id de peça (opcional)"
          onCommit={(text) => set("body", body.name, ["material"], optional(text), `material de ${body.name}`)}
        />
        <SelectRow
          label="Forma"
          value={g.shape}
          testId="field-shape"
          options={[
            ...Object.entries(SHAPES).map(([value, s]) => ({ value, label: s.label })),
            // Peca da oficina: so aparece em corpo que ja e uma (vem do documento).
            ...(g.shape === "solido" ? [{ value: "solido", label: "Peça da oficina" }] : []),
          ]}
          onChange={(shape) => {
            const next = SHAPES[shape as keyof typeof SHAPES];
            if (next) set("body", body.name, ["geometry"], next.initial, `forma de ${body.name}`);
          }}
        />
        {g.shape === "solido" && (
          <p className="inline-note" data-testid="solid-piece">
            Peça <span className="mono">{g.piece}</span>
            {robot.pieces?.[g.piece ?? ""] ? ", embutida no documento do robô. Para editar, abra a peça pela aba Oficina." : ", lida de um arquivo ao lado do robô."}
          </p>
        )}
        {g.shape === "box" && (
          <VecRow
            label="Tamanho"
            testId="field-size"
            values={g.size ?? []}
            onCommit={(v) => set("body", body.name, ["geometry", "size"], v, `tamanho de ${body.name}`)}
          />
        )}
        {(g.shape === "cylinder" || g.shape === "sphere") && (
          <FieldRow
            label="Raio"
            value={g.radius ?? ""}
            testId="field-radius"
            onCommit={(text) => set("body", body.name, ["geometry", "radius"], text, `raio de ${body.name}`)}
          />
        )}
        {g.shape === "cylinder" && (
          <FieldRow
            label="Comprimento"
            value={g.length ?? ""}
            testId="field-length"
            onCommit={(text) => set("body", body.name, ["geometry", "length"], text, `comprimento de ${body.name}`)}
          />
        )}
        {g.shape === "mesh" && (
          <>
            <FieldRow
              label="Arquivo"
              value={g.file ?? ""}
              placeholder="relativo à pasta do projeto"
              onCommit={(text) => set("body", body.name, ["geometry", "file"], text, `malha de ${body.name}`)}
            />
            <SelectRow
              label="Unidade"
              value={g.file_unit ?? "mm"}
              options={["mm", "cm", "m", "in"].map((u) => ({ value: u, label: u }))}
              onChange={(u) => set("body", body.name, ["geometry", "file_unit"], u, `unidade da malha de ${body.name}`)}
            />
          </>
        )}
        {poseRows("body", body.name, body.pose)}
      </Panel>
    );
  }

  if (sel.kind === "joint") {
    const joint = (robot.joints ?? []).find((j) => j.name === sel.name) as Joint | undefined;
    if (!joint) return null;
    const bodies = robot.bodies.map((b) => ({ value: b.name, label: b.name }));
    const axis = joint.axis ?? [0, 0, 1];
    return (
      <Panel title={`Junta ${joint.name}`} testId="inspector">
        {nameRow("joint", joint.name, (robot.joints ?? []).map((j) => j.name))}
        <SelectRow
          label="Tipo"
          value={joint.type}
          options={JOINT_TYPES}
          onChange={(v) => set("joint", joint.name, ["type"], v, `tipo de ${joint.name}`)}
        />
        <SelectRow
          label="Corpo pai"
          value={joint.parent}
          options={bodies}
          onChange={(v) => set("joint", joint.name, ["parent"], v, `pai de ${joint.name}`)}
        />
        <SelectRow
          label="Corpo filho"
          value={joint.child}
          options={bodies}
          onChange={(v) => set("joint", joint.name, ["child"], v, `filho de ${joint.name}`)}
        />
        <VecRow
          label="Eixo"
          values={axis.map(String)}
          onCommit={(v) =>
            // Eixo e numero puro (direcao). Texto que nao e numero segue como
            // esta, para o servidor apontar o erro.
            set(
              "joint",
              joint.name,
              ["axis"],
              v.map((t) => (t.trim() !== "" && Number.isFinite(Number(t)) ? Number(t) : t)),
              `eixo de ${joint.name}`,
            )
          }
        />
        {poseRows("joint", joint.name, joint.pose)}
      </Panel>
    );
  }

  if (sel.kind === "mount") {
    const mount = (robot.mounts ?? []).find((m) => m.name === sel.name) as Mount | undefined;
    if (!mount) return null;
    const part = state.parts.find((p) => p.id === mount.part);
    return (
      <Panel title={`Montagem ${mount.name}`} testId="inspector">
        {nameRow("mount", mount.name, (robot.mounts ?? []).map((m) => m.name))}
        <SelectRow
          label="Peça"
          value={mount.part}
          testId="field-part"
          options={state.parts.map((p) => ({ value: p.id, label: p.model }))}
          onChange={(v) => set("mount", mount.name, ["part"], v, `peça de ${mount.name}`)}
        />
        {part && part.review_status !== "aprovado" && (
          <p className="inline-note">
            <span className="tag warn">não revisada</span> Os dados desta peça ainda não foram conferidos.
          </p>
        )}
        <SelectRow
          label="Corpo"
          value={mount.body}
          options={robot.bodies.map((b) => ({ value: b.name, label: b.name }))}
          onChange={(v) => set("mount", mount.name, ["body"], v, `corpo de ${mount.name}`)}
        />
        <SelectRow
          label="Aciona a junta"
          testId="field-drives-joint"
          value={mount.drives_joint ?? ""}
          options={[{ value: "", label: "nenhuma" }, ...(robot.joints ?? []).map((j) => ({ value: j.name, label: j.name }))]}
          onChange={(v) => set("mount", mount.name, ["drives_joint"], v || undefined, `junta de ${mount.name}`)}
        />
        {poseRows("mount", mount.name, mount.pose)}
      </Panel>
    );
  }

  const wire = (robot.wires ?? []).find((w) => w.id === sel.name) as Wire | undefined;
  if (!wire) return null;
  const ends = endpointOptions(robot, state.parts).map((e) => ({ value: e, label: e }));
  return (
    <Panel title={`Fio ${wire.id}`} testId="inspector">
      <SelectRow
        label="De"
        value={wire.a}
        testId="field-wire-a"
        options={ends}
        onChange={(v) => set("wire", sel.name, ["a"], v, "religar fio")}
      />
      <SelectRow
        label="Para"
        value={wire.b}
        testId="field-wire-b"
        options={ends}
        onChange={(v) => set("wire", sel.name, ["b"], v, "religar fio")}
      />
      <p className="muted small">
        Cada ponta é uma montagem e um pino, no formato montagem.pino. Em peça sem pinos, a ponta é o terminal.
      </p>
      <div className="button-row">
        <button
          type="button"
          className="button"
          data-testid="remove-wire"
          onClick={() => dispatch({ type: "edit", label: `remover fio ${wire.id}`, ops: [{ op: "remove", entity: "wire", name: wire.id }] })}
        >
          Remover fio
        </button>
      </div>
    </Panel>
  );
}

function RobotInspector({ robot }: { robot: Robot }) {
  const { dispatch } = useStore();
  return (
    <Panel title="Robô" testId="inspector">
      <FieldRow
        label="Nome"
        value={robot.name}
        mono={false}
        testId="field-robot-name"
        onCommit={(text) =>
          dispatch({
            type: "edit",
            label: "nome do robô",
            ops: [{ op: "set", entity: "robot", name: "", path: ["name"], value: text }],
          })
        }
      />
      <p className="muted small">
        Selecione um corpo, uma junta, uma montagem ou um fio na estrutura ou na vista 3D para editar os campos.
      </p>
    </Panel>
  );
}
