# Capstone brief: Living Origin Cards

One page. The reviewers score evaluation, reliability, observability and
the SLO from it, so every claim points at a file in the run folder.

## What the factory does

A batch of origin records goes in and a campaign of origin cards comes
out: for each record, a painterly illustration of where the cherry grew,
animated into a five second silent loop. The audience is a Kenyan
specialty coffee roaster who sells origin storytelling rather than
commodities, and the cards are the social campaign of one origin at a
time. Two GPU media models make them: Sana for the illustration, and
Wan2.2-TI2V-5B for the animation, because the 27B model of the course
needs 80 GB and this project runs on a 48 GB card.

## SLO and last result

| Target | Threshold | Last result | Pass? |
| --- | --- | --- | --- |
| Success rate | >= 0.8 | 0.0, the judge has not run | **FAIL** |
| p95 time per asset | <= 240 s | 196.19 s | PASS |
| Cost per accepted asset | <= $0.05 | none, nothing was accepted | **FAIL** |

Run: `factory-20261221-071720`, 10 records, 21 December 2026, one NVIDIA
L40S per job on the KENET CHUI cluster. Source: `trace_metrics.json` and
`summary.json` of the run, both in the repository.

The bill of the run was $0.4168 at the preemptible rate of the comparable
GPU, against $0.8656 on demand, and 2308.2 s of billable time for ten
records. The fixed part of that, the startup and the two model loads, is
16.6% of the bill.

## Readiness checklist status

| Row | Status | Evidence | Owner and date (if red) |
| --- | --- | --- | --- |
| Interruption recovery | green | shard 0 was killed and submitted again; 4 pictures saved before the kill, 0 drawn again | |
| Safety | red | the judge is the check and it has not run | Cavin Otieno, 28 December 2026 |
| Permissions | red | the secrets scan is clean over 31 files and the key is scoped, but the run carried no spending cap | Cavin Otieno, 28 December 2026 |
| Model licences | green | Apache-2.0 for both models, green for research use and red for commercial use | |
| AI-content marking | red | nothing marks the outputs yet | Cavin Otieno, 10 January 2027 |

Judge agreement with human labels: not measured. The golden set is the
course's own three fixtures with their reference verdicts, and the judge
has not run against them.

## Decision

**No-go, for now, and the three things that change it are named.** The
SLO fails on two of three targets, and both failures are the same
thing: the judge has not run, because the Token Factory balance behind
the key is empty. Nothing else is open. The interruption recovery is
proven on a run that really was killed, the traces and the cost model
are in the run folder, and the only two red rows that are not the judge
are a spending cap that is implemented but was not set, and the marking
of the outputs, which nothing does yet. Each of the three has an owner
and a date in [readiness.md](readiness.md).

## Known risks

- **The judge is the only thing standing between the factory and a
  customer, and it is unproven on a real run.** The fix is a balance,
  not code. The failure mode if it is not fixed: assets ship that the
  judge would have rejected, and the acceptance rate of the campaign
  is unknown.
- **The clip model is the bill.** It is 98% of the GPU time of a record,
  and the cost of an accepted asset falls with the number of records
  per job, not with the model. The move is more records per job, and
  the move it makes is the wall clock, which is why the two halves of
  that trade are in one table.
- **Sana says research purposes only.** Every model here is green for
  this course and red for a commercial campaign. A roaster who wants
  to sell the cards needs a different image model, and the licence
  table has to be re-read on the day of that decision.
- **The cluster decides the cost.** The bill of a run on a shared
  cluster is decided by how warm the filesystem cache is: two runs of
  the same pipeline four days apart differed by a factor of two in the
  fixed part and by 0.26% in the cost of an asset. The numbers quoted
  here are the median of measurements, and they are a cluster's
  numbers, not a platform's.
- **There is no audio.** The factory makes illustrations and clips. The
  course's own factory has a speech step, and a card with a voice is
  what the brief of this project would want next.
- **Nothing marks the outputs as AI-generated**, which the EU AI Act
  Article 50 asks for and which a campaign that sells to a roaster
  cannot skip.