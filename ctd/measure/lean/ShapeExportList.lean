/-
由 ShapeExport.lean 生成（2024 年以前的工具链中 importModules 取 List），内容相同，勿手改。
步骤 0.1 导出器：载入给定模块，导出环境中全部常量的内核信息，供形状计算（shape.py）使用。
每行一个 JSON：n 名字，m 所在模块，k 类别，aux 是否为自动生成的辅助声明，
tc / vc 类型与值中引用的常量，ts / vs 类型与值的表达式节点数（树计、带上限）。
只用 Lean 4 各版本共有的接口（Environment、ConstantInfo、Expr.getUsedConstants），以便在样本 B 的各个工具链上编译。
用法：export.sh <输出.jsonl> <模块1> [<模块2> ...]（在 Lean 工程目录内运行；export.sh 按工具链选择 importModules 的参数类型）
-/
import Lean
open Lean

def kindOf : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque" | .quotInfo _ => "quot" | .inductInfo _ => "induct"
  | .ctorInfo _ => "ctor" | .recInfo _ => "rec"

def valueOf : ConstantInfo → Option Expr
  | .defnInfo v => some v.value | .thmInfo v => some v.value | .opaqueInfo v => some v.value | _ => none

/-- 表达式节点数（树计），超过上限即停 -/
partial def exprSize (e : Expr) (fuel : Nat := 1000000) : Nat :=
  let rec go (e : Expr) (acc : Nat) : Nat :=
    if acc > fuel then acc else
    match e with
    | .app f a => go a (go f (acc + 1))
    | .lam _ t b _ => go b (go t (acc + 1))
    | .forallE _ t b _ => go b (go t (acc + 1))
    | .letE _ t v b _ => go b (go v (go t (acc + 1)))
    | .mdata _ b => go b acc
    | .proj _ _ b => go b (acc + 1)
    | _ => acc + 1
  go e 0

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  -- 编译成本机程序时，载入模块须显式允许执行其初始化代码（如 Mathlib 以初始化代码注册的语法），否则导入报 parser … was not found
  enableInitializersExecution
  let out := args.head!
  let ms := (args.drop 1).filter (· ≠ "")
  let env ← importModules (ms.map (fun m => ({ module := m.toName } : Import))) {} (trustLevel := 1024)
  let mods := env.header.moduleNames
  let h ← IO.FS.Handle.mk out .write
  let mut cnt := 0
  for (n, ci) in env.constants.map₁.toList do
    let mod := match env.getModuleIdxFor? n with
      | some i => mods[i.toNat]!.toString | none => ""
    let aux := n.isInternal || isAuxRecursor env n || isNoConfusion env n
      || (match ci with | .ctorInfo _ => true | .recInfo _ => true | _ => false)
    let v := valueOf ci
    let vc : Array Name := match v with | some e => e.getUsedConstants | none => #[]
    let j := Json.mkObj [
      ("n", toJson n.toString), ("m", toJson mod), ("k", toJson (kindOf ci)), ("aux", toJson aux),
      ("tc", toJson (ci.type.getUsedConstants.map (·.toString))),
      ("vc", toJson (vc.map (·.toString))),
      ("ts", toJson (exprSize ci.type)), ("vs", toJson (match v with | some e => exprSize e | none => 0))]
    h.putStrLn j.compress
    cnt := cnt + 1
  IO.println s!"done {cnt}"
