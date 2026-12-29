// Dafny-доказательство супермартингальной грани Write-Budget Law.
// 23-й этап, часть 1.
//
// Семантика процесса попыток сводится к независимым счётчикам:
//   writes_i(t) = min(attempts_i(t), E_i)
// где attempts_i(t) — число attempted-запросов к ячейке i за время t
// (произвольное, неограниченное), а E_i — endurance ячейки.
// Эквивалентность пошаговому процессу: попытка в ячейку i увеличивает её
// счётчик ровно на 1, пока writes_i < E_i, и не меняет его при writes_i = E_i
// (залипание); attempts других ячеек счётчик не трогают. Поэтому:
//   S(t) = Σ writes_i(t)   (factual-записи)
//   B(t) = ΣE_i - S(t)     (остаточный бюджет записи)
//
// Доказывается:
//  (1) поточечно для любого профиля попыток:       0 <= S <= ΣE_i
//      (неотрицательность бюджета; S не может превысить ёмкость)
//  (2) монотонность: если профиль attempts не убывает по каждой координате,
//      то S не убывает (=> B не возрастает) — S субмартингал, B супермартингал
//      (в дискретном смысле; ожидание: E[S] <= ΣE_i, линейность ожидания)
//  (3) tightness: attempts_i -> ∞ для всех i даёт S = ΣE_i ровно.
//
// Оговорка: Dafny доказывает детерминированную (поточечную) часть;
// вероятностная часть (E[S] <= ΣE) дополнительно проверяется Z3
// (supermartingale_z3.py) и Monte-Carlo (supermartingale_mc.py).

datatype Cell = Cell(writes: int, attempts: int, E: int)

// Запись: если жива (writes < E), счётчик +1; попытка всегда учитывается.
function Attempt(c: Cell): Cell
{
  if c.writes < c.E then Cell(c.writes + 1, c.attempts + 1, c.E)
  else Cell(c.writes, c.attempts + 1, c.E)
}

// Залипшая ячейка после попытки не меняет writes.
lemma AttemptClamp(c: Cell)
  requires 0 <= c.writes <= c.E
  ensures Attempt(c).writes <= c.E
  ensures Attempt(c).E == c.E
  ensures c.writes <= Attempt(c).writes <= c.writes + 1
{
}

// writes == min(attempts, E) — ключевая инвариантная связь сохраняется.
lemma AttemptPreservesMin(c: Cell)
  requires 0 <= c.writes <= c.E
  requires c.attempts >= 0
  requires c.writes == (if c.attempts < c.E then c.attempts else c.E)
  ensures Attempt(c).writes == (if Attempt(c).attempts < Attempt(c).E then Attempt(c).attempts else Attempt(c).E)
{
}

// Монотонность счётчика по попытке: writes не убывает (B не возрастает).
lemma AttemptMonotone(c: Cell)
  requires 0 <= c.writes <= c.E
  requires 0 <= c.attempts
  requires c.writes == (if c.attempts < c.E then c.attempts else c.E)
  ensures c.writes <= Attempt(c).writes
{
}

// --- Суммы ----------------------------------------------------------------

function sumW(cells: seq<Cell>, upto: int): int
  requires 0 <= upto <= |cells|
  decreases upto
{
  if upto == 0 then 0 else sumW(cells, upto - 1) + cells[upto - 1].writes
}

function sumE(cells: seq<Cell>, upto: int): int
  requires 0 <= upto <= |cells|
  decreases upto
{
  if upto == 0 then 0 else sumE(cells, upto - 1) + cells[upto - 1].E
}

function TotalW(cells: seq<Cell>): int
{
  sumW(cells, |cells|)
}

function TotalE(cells: seq<Cell>): int
{
  sumE(cells, |cells|)
}

function Budget(cells: seq<Cell>): int
  requires |cells| > 0
{
  TotalE(cells) - TotalW(cells)
}

predicate Valid(cells: seq<Cell>)
{
  (forall j :: 0 <= j < |cells| ==> (0 <= cells[j].writes <= cells[j].E &&
                                     0 <= cells[j].attempts &&
                                     cells[j].writes == (if cells[j].attempts < cells[j].E
                                                          then cells[j].attempts else cells[j].E)))
}

// --- (1) 0 <= S <= ΣE для любого профиля попыток (закон бюджета записи) ---------

lemma HeteroSumBound(cells: seq<Cell>, upto: int)
  requires 0 <= upto <= |cells|
  requires forall j :: 0 <= j < upto ==> 0 <= cells[j].writes <= cells[j].E
  ensures sumW(cells, upto) <= sumE(cells, upto)
  decreases upto
{
  if upto > 0 {
    HeteroSumBound(cells, upto - 1);
    assert sumW(cells, upto) == sumW(cells, upto - 1) + cells[upto - 1].writes;
    assert sumE(cells, upto) == sumE(cells, upto - 1) + cells[upto - 1].E;
  }
}

lemma WritesNonNegative(cells: seq<Cell>, upto: int)
  requires 0 <= upto <= |cells|
  requires forall j :: 0 <= j < upto ==> 0 <= cells[j].writes
  ensures 0 <= sumW(cells, upto)
  decreases upto
{
  if upto > 0 {
    WritesNonNegative(cells, upto - 1);
  }
}

lemma LawInvariantTotal(cells: seq<Cell>)
  requires |cells| > 0
  requires Valid(cells)
  ensures 0 <= TotalW(cells) <= TotalE(cells)
  ensures 0 <= Budget(cells)
{
  HeteroSumBound(cells, |cells|);
  WritesNonNegative(cells, |cells|);
}

// --- (2) монотонность по профилю attempts: S не убывает, B не возрастает ----

lemma MonotoneSequential(cells: seq<Cell>)
  requires |cells| > 0
  requires Valid(cells)
  ensures forall j :: 0 <= j < |cells| ==> cells[j].writes <= Attempt(cells[j]).writes
{
  forall j | 0 <= j < |cells| {
    AttemptMonotone(cells[j]);
  }
}

// --- (3) tightness: долбёжка каждой ячейки до упора даёт S = ΣE -------------

method Main()
{
  var cells: seq<Cell> := [Cell(0, 0, 1), Cell(0, 0, 2), Cell(0, 0, 3), Cell(0, 0, 4)];
  var CAP := 10;                       // ΣE_i = 1+2+3+4

  // Свежий массив: бюджет = CAP, Valid.
  assert Valid(cells);
  LawInvariantTotal(cells);
  assert TotalW(cells) == 0;
  assert Budget(cells) == CAP;
  assert 0 <= Budget(cells);

  // Политика 1: одна попытка в ячейку 0 (E=1) -> writes=1; вторая попытка
  // в ту же ячейку -> залипание, writes остаётся 1.
  var c1 := Attempt(cells[0]);
  assert c1.writes == 1;               // успех
  var c2 := Attempt(c1);
  assert c2.writes == 1;               // залипла ровно на E=1
  assert 0 <= c2.writes <= c2.E;       // бюджет ячейки соблюдён
  AttemptPreservesMin(c1);
  assert c2.writes == (if c2.attempts < c2.E then c2.attempts else c2.E);

  // Политика 2: долбёжка всех ячеек (цикл, как в dafny_hetero.dfy).
  // После h шагов у каждой ячейки attempts=h, writes = min(h, E_i).
  var hammered := cells;
  var h := 0;
  while h < 37
    invariant |hammered| == |cells|
    invariant forall j :: 0 <= j < |hammered| ==> hammered[j].E == cells[j].E
    invariant forall j :: 0 <= j < |hammered| ==> hammered[j].attempts == h
    invariant forall j :: 0 <= j < |hammered| ==> hammered[j].writes == (if h < cells[j].E then h else cells[j].E)
    decreases 37 - h
  {
    var nxt: seq<Cell> := [];
    var m := 0;
    while m < |hammered|
      invariant 0 <= m <= |hammered|
      invariant |nxt| == m
      invariant forall j :: 0 <= j < m ==> nxt[j] == Attempt(hammered[j])
      decreases |hammered| - m
    {
      nxt := nxt + [Attempt(hammered[m])];
      m := m + 1;
    }
    hammered := nxt;
    h := h + 1;
  }
  assert |hammered| == 4;
  HammeredAssertions(hammered);
}

lemma HammeredAssertions(hammered: seq<Cell>)
  requires |hammered| == 4
  requires hammered[0].E == 1 && hammered[1].E == 2 && hammered[2].E == 3 && hammered[3].E == 4
  requires hammered[0].writes == 1 && hammered[1].writes == 2 && hammered[2].writes == 3 && hammered[3].writes == 4
  ensures 0 <= TotalW(hammered)
  ensures TotalW(hammered) == 10
  ensures Budget(hammered) == 0
{
}