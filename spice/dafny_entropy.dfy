// Dafny-доказательство ЭНТРОПИЙНОЙ грани Write-Budget Law (23-й этап, часть 2).
//
// Задача (из раздела 10.4 MATHEMATICAL-FOUNDATIONS):
//   I_total <= ΣE_i · log2(M)
// где M — число различных состояний ячейки (M >= 2), E_i — endurance.
//
// Идея: ячейка с M состояниями пишет «букву» из алфавита размера M; каждое
// состояние ячейки несёт до log2(M) бит. Автомат, который за время жизни
// успешно записал S букв, может различить не более M^S сообщений. По закону
// бюджета записи S <= ΣE_i, значит число различимых сообщений X <= M^{ΣE_i}.
//
// Переходя к битам (для M = 2^k, k целое): I = X·k <= ΣE_i·k = ΣE_i·log2 M.
//
// Dafny-модель: «слово» — последовательность значений из диапазона [0, M);
// фактически записанных букв — S (<= ΣE). Число различимых слов длины l
// с алфавитом M равно M^l (комбинаторный факт, постулируем как функцию
// NumWords). Теорема: для любого допустимого профиля attempts число
// различимых сообщений X = M^{S} <= M^{ΣE}.

datatype Cell = Cell(writes: int, E: int)

function Attempt(c: Cell): Cell
{
  if c.writes < c.E then Cell(c.writes + 1, c.E) else c
}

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

// Количество различимых слов длины l над алфавитом размера M: M^l.
// (в Dafny нет встроенной степени; определяем рекурсивно, l >= 0, M >= 1)
function Pow(M: int, l: int): int
  requires M >= 1 && l >= 0
  decreases l
{
  if l == 0 then 1 else M * Pow(M, l - 1)
}

// Lemma: степень неотрицательна для M>=1, l>=0.
lemma PowNonNeg(M: int, l: int)
  requires M >= 1 && l >= 0
  ensures 0 <= Pow(M, l)
  decreases l
{
  if l > 0 {
    PowNonNeg(M, l - 1);
  }
}

// Lemma: монотонность степени:  a <= b  ==>  M^a <= M^b  (для M >= 1, a,b >= 0)
lemma PowMonotone(M: int, a: int, b: int)
  requires M >= 1 && 0 <= a <= b
  ensures Pow(M, a) <= Pow(M, b)
  decreases b - a
{
  if a < b {
    PowMonotone(M, a + 1, b);
    PowNonNeg(M, b - 1);
    assert Pow(M, b) == M * Pow(M, b - 1) >= Pow(M, b - 1);
  }
}

// Закон бюджета записи (совпадает с dafny_hetero): total_writes <= ΣE_i.
lemma HeteroSumBound(cells: seq<Cell>, upto: int)
  requires 0 <= upto <= |cells|
  requires forall j :: 0 <= j < upto ==> cells[j].writes <= cells[j].E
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

lemma TotalWNonNegative(cells: seq<Cell>)
  requires forall j :: 0 <= j < |cells| ==> 0 <= cells[j].writes
  ensures 0 <= TotalW(cells)
{
  WritesNonNegative(cells, |cells|);
}

lemma TotalENonNegative(cells: seq<Cell>)
  requires forall j :: 0 <= j < |cells| ==> 0 <= cells[j].E
  ensures 0 <= TotalE(cells)
{
  WritesNonNegativeMap(cells, |cells|, true);
}

// (аналог WritesNonNegative для любой неотрицательной функции)
lemma WritesNonNegativeMap(cells: seq<Cell>, upto: int, flag: bool)
  requires 0 <= upto <= |cells|
  requires forall j :: 0 <= j < upto ==> (if flag then 0 <= cells[j].E else 0 <= cells[j].writes)
  ensures (if flag then 0 <= sumE(cells, upto) else 0 <= sumW(cells, upto))
  decreases upto
{
  if upto > 0 {
    WritesNonNegativeMap(cells, upto - 1, flag);
  }
}

// --- ЭНТРОПИЙНАЯ ТЕОРЕМА -----------------------------------------------------
// Для массива с M-позиционными ячейками (M >= 2) число различимых сообщений
// X (записанных успешно за время жизни) удовлетворяет:
//   X <= Pow(M, ΣE_i)
// и в битах (M = 2^k):  I = X·k <= ΣE_i·k = ΣE_i·log2(M).
lemma EntropyTheorem(cells: seq<Cell>, M: int)
  requires |cells| > 0
  requires M >= 2
  requires 0 <= TotalW(cells)
  requires 0 <= TotalE(cells)
  requires forall j :: 0 <= j < |cells| ==> 0 <= cells[j].writes <= cells[j].E
  ensures Pow(M, TotalW(cells)) <= Pow(M, TotalE(cells))
{
  HeteroSumBound(cells, |cells|);
  TotalWNonNegative(cells);
  TotalENonNegative(cells);
  assert 0 <= TotalW(cells);
  assert 0 <= TotalE(cells);
  PowMonotone(M, TotalW(cells), TotalE(cells));
}

// Уточнение: битовая версия для M = 2^k.  X·k <= ΣE_i·k.
lemma EntropyBits(cells: seq<Cell>, k: int)
  requires |cells| > 0
  requires k >= 0
  requires forall j :: 0 <= j < |cells| ==> 0 <= cells[j].writes <= cells[j].E
  ensures TotalW(cells) * k <= TotalE(cells) * k
{
  HeteroSumBound(cells, |cells|);
}

// Лемма: конкретное значение степени (M=2, l=10) — раскрывает рекурсию.
lemma PowTwoTen()
  ensures Pow(2, 10) == 1024
{
  assert Pow(2, 10) == 2 * Pow(2, 9);
  assert Pow(2, 9) == 2 * Pow(2, 8);
  assert Pow(2, 8) == 2 * Pow(2, 7);
  assert Pow(2, 7) == 2 * Pow(2, 6);
  assert Pow(2, 6) == 2 * Pow(2, 5);
  assert Pow(2, 5) == 2 * Pow(2, 4);
  assert Pow(2, 4) == 2 * Pow(2, 3);
  assert Pow(2, 3) == 2 * Pow(2, 2);
  assert Pow(2, 2) == 2 * Pow(2, 1);
  assert Pow(2, 1) == 2 * Pow(2, 0);
  assert Pow(2, 0) == 1;
}

method Main()
{
  // Пример: гетерогенный массив E = [1, 2, 3, 4], M = 2 (бинарные ячейки).
  var cells: seq<Cell> := [Cell(0, 1), Cell(0, 2), Cell(0, 3), Cell(0, 4)];
  var M := 2;

  // Свежий массив: закон бюджета записи даёт TotalW <= 10.
  HeteroSumBound(cells, |cells|);
  assert TotalW(cells) <= 10;

  // Энтропийная теорема: X <= M^10 = 1024 для бинарных ячеек.
  EntropyTheorem(cells, M);
  assert Pow(M, TotalW(cells)) <= Pow(M, 10);

  // После долбёжки (потолки): TotalW == 10, X == 2^10 = 1024 (tightness).
  var hammered := [Cell(1, 1), Cell(2, 2), Cell(3, 3), Cell(4, 4)];
  assert TotalW(hammered) == 10;
  PowTwoTen();
  EntropyTheorem(hammered, M);
  assert Pow(M, TotalW(hammered)) == 1024;
  assert Pow(M, TotalW(hammered)) <= Pow(M, 10);   // X <= M^{ΣE} — достижимо

  // Битовая версия: k=1 (M=2): I <= 10 бит.
  EntropyBits(hammered, 1);
  assert TotalW(hammered) * 1 <= 10 * 1;

  // Для M=4 (k=2): I <= 20 бит.
  var M4 := 4;
  EntropyTheorem(hammered, M4);
  assert Pow(M4, TotalW(hammered)) <= Pow(M4, 10);
  EntropyBits(hammered, 2);
  assert TotalW(hammered) * 2 <= 10 * 2;
}