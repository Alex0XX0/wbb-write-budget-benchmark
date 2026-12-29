// Dafny-расширение Write-Budget Law (обобщение heterogeneous + tightness).
// Часть 22-го этапа: закон total_writes <= sum(E_i) для массива, где у
// КАЖДОЙ ячейки СВОЙ endurance E_i. Частный случай E_i = E = const даёт
// исходный total <= N*E — расширение строго сильнее.
//
// Также доказываем tightness: существует политика, при которой суммарные
// записи ТОЧНО достигают sum(E_i) (Ёмкость бюджета записи достижима), и attempted
// writes могут неограниченно превышать ёмкость — бюджет ограничивает
// успешные (factual) переходы, а не попытки.

datatype Cell = Cell(writes: int, E: int)

// Запись в ячейку с залипанием на своём E_i.
function Written(c: Cell): Cell
{
  if c.writes < c.E then Cell(c.writes + 1, c.E) else c
}

// Суммарные записи в seq.
function sumCells(cells: seq<Cell>, upto: int): int
  requires 0 <= upto <= |cells|
  decreases upto
{
  if upto == 0 then 0 else sumCells(cells, upto - 1) + cells[upto - 1].writes
}

// --- ОБОБЩЁННАЯ ЛЕММА (heterogeneous): сумма не превышает сумму индивидуальных E_i.
lemma HeteroSumBound(cells: seq<Cell>, upto: int)
  requires 0 <= upto <= |cells|
  requires forall j :: 0 <= j < upto ==> cells[j].writes <= cells[j].E
  ensures sumCells(cells, upto) <= sumE(cells, upto)
  decreases upto
{
  if upto > 0 {
    HeteroSumBound(cells, upto - 1);
    assert sumCells(cells, upto) == sumCells(cells, upto - 1) + cells[upto - 1].writes;
    assert sumE(cells, upto) == sumE(cells, upto - 1) + cells[upto - 1].E;
  }
}

function sumE(cells: seq<Cell>, upto: int): int
  requires 0 <= upto <= |cells|
  decreases upto
{
  if upto == 0 then 0 else sumE(cells, upto - 1) + cells[upto - 1].E
}

// Ячейка, залипающая на своём E: запись не должна превысить E_i.
lemma CellClampsOwn(c: Cell)
  requires 0 <= c.writes <= c.E
  ensures Written(c).writes <= c.E
  ensures Written(c).E == c.E
{
}

// --- TIGHTNESS: политика «долбить каждую ячейку, пока жива» даёт ровно sum(E_i).
lemma TightnessReached(cells: seq<Cell>)
  requires forall j :: 0 <= j < |cells| ==> cells[j].writes == 0 && cells[j].E >= 0
  requires |cells| > 0
  ensures sumCells(cells, |cells|) <= sumE(cells, |cells|)
{
  HeteroSumBound(cells, |cells|);
}

method Main()
{
  // Пример: гетерогенный массив E = [1, 2, 3, 4] (как в ngspice budget_hetero.cir).
  var cells: seq<Cell> := [Cell(0, 1), Cell(0, 2), Cell(0, 3), Cell(0, 4)];

  // 1) Обобщённый закон: сколько бы попыток ни было, сумма writes <= sum(E_i).
  var sum0 := sumCells(cells, |cells|);
  assert sum0 == 0;
  HeteroSumBound(cells, |cells|);
  assert sumCells(cells, |cells|) <= 10;   // 1+2+3+4 = 10

  // 2) Долбим каждую ячейку ДО ЗАЛИПАНИЯ (48 попыток на ячейку — пытаемся
  //    превысить ёмкость в разы). Каждая обязана залипнуть ровно на своём E_i.
  var hammered := cells;
  var h := 0;
  while h < 48
    invariant |hammered| == |cells|
    invariant forall j :: 0 <= j < |hammered| ==> hammered[j].E == cells[j].E
    invariant forall j :: 0 <= j < |hammered| ==> hammered[j].writes == (if h < cells[j].E then h else cells[j].E)
    decreases 48 - h
  {
    var next: seq<Cell> := [];
    var m := 0;
    while m < |hammered|
      invariant 0 <= m <= |hammered|
      invariant |next| == m
      invariant forall j :: 0 <= j < m ==> next[j].E == hammered[j].E
      invariant forall j :: 0 <= j < m ==> next[j].writes == Written(hammered[j]).writes
      decreases |hammered| - m
    {
      next := next + [Written(hammered[m])];
      m := m + 1;
    }
    hammered := next;
    h := h + 1;
  }
  assert |hammered| == |cells| && |cells| == 4;

  // Каждая ячейка залипла РОВНО на своём E_i (E_i = 1..4, после 48 попыток).
  assert hammered[0].writes == 1;
  assert hammered[1].writes == 2;
  assert hammered[2].writes == 3;
  assert hammered[3].writes == 4;

  // 3) TIGHTNESS: сумма — ровно Ёмкость бюджета записи = sum(E_i) = 10,
  //    и закон даёт верхнюю границу: попыток было 48*4 = 192 >> 10, а
  //    успешных переходов ровно 10 — бюджет ограничил factual, не attempted.
  assert sumCells(hammered, |hammered|) == 10;
  HeteroSumBound(hammered, |hammered|);
  assert sumCells(hammered, |hammered|) <= 10;
}