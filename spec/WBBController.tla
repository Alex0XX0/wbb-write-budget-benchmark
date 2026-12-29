---- MODULE WBBController ----
EXTENDS Naturals

CONSTANTS N, E

VARIABLES cnt, total, mode

Init == cnt = [i \in 1..N |-> 0] /\ total = 0 /\ mode = "learn"

Learn(i) ==
  /\ mode = "learn"
  /\ cnt[i] < E
  /\ cnt' = [cnt EXCEPT ![i] = @ + 1]
  /\ total' = total + 1
  /\ mode' = IF total + 1 = N * E THEN "fallback" ELSE "learn"

Fallback ==
  /\ mode = "fallback"
  /\ UNCHANGED <<cnt, total, mode>>

Next == \/ \E i \in 1..N: Learn(i)
        \/ Fallback

Inv == total <= N * E
       /\ \A i \in 1..N: cnt[i] <= E
       /\ (mode = "fallback") <=> (total = N * E)

Spec == Init /\ [][Next]_<<cnt, total, mode>>
====
