# NeuroCatch

**Can an agent learn to predict its next observation from pixels and its own actions?**

NeuroCatch explores that question in forty-eight small, reproducible experiments. Start with a browser-based catching task, then try spiking motor control, homeostasis, structural plasticity, short-term planning and visual prediction in a 2D arcade simulator.

[한국어 실험 보고서 · 방법, 결과 및 한계](EXPERIMENTS.ko.md) · [Raw prediction results](sense.csv)

![Experiment 08 showing the observed frame on the left and the prediction with errors highlighted on the right](preview.png)

In experiment 08, pink pixels mark a mismatch between the predicted and observed frames. The orange box locates the region with the largest error. The overlays are drawn after inference.

## Quick start

Download the repository and open **index.html** for the first experiment. It runs locally without a server. The browser interface is in Korean.

For the Python experiments, use Python 3.14 and a desktop environment. The following commands run the integrated demo on Windows in PowerShell.

~~~powershell
git clone https://github.com/kkalrak/neurocatch.git
cd neurocatch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\integrated.cmd
~~~

On macOS or Linux, from the repository root, use the virtual environment directly.

~~~sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python integrated.py --watch
~~~

Press **Esc** to exit. The integrated demo starts from scratch and saves motion estimates and event associations to integrated_memory.json. A green outline marks the inferred body. Orange lines show extrapolated motion. The controls reverse after 600 frames. The agent sees the rendered image including the score and lives display, and retains its own action history. It uses no pretrained checkpoint.

For the side-by-side prediction demo pictured above, run **sense.cmd** or **python sense.py --watch**. Experiment 08 starts with empty memory and saves its learned motion statistics to sense_memory.json after an episode or on exit. Move that file aside to start fresh. The benchmark uses a separate model.

## Experiments

Run each Python entry point with **--watch** for a live demo. Running it without that flag regenerates its benchmark files. The experiments are related prototypes with different inputs and objectives.

| # | Question | Entry point | Measurements |
|---|---|---|---|
| 01 | Can predictable feedback teach catching? | [index.html](index.html) | [Catch rate](results.csv) |
| 02 | Can spiking neurons learn movement? | [pilot.py](pilot.py) | [Transfer](spikes.csv), [control](pilot.csv) |
| 03 | What happens when controls reverse mid-game? | [adaptive.py](adaptive.py) | [Adaptation](adaptive.csv) |
| 04 | How do internal energy and damage change behavior? | [homeostasis.py](homeostasis.py) | [Regulation](body.csv) |
| 05 | Which connections can be pruned safely? | [plastic.py](plastic.py) | [Prediction](plastic.csv), [play](plastic_play.csv) |
| 06 | Does forecasting motion improve avoidance? | [dream.py](dream.py) | [Rollouts](dream.csv) |
| 07 | Can visual detections replace game coordinates? | [vision.py](vision.py) | [Detection](vision.csv) |
| 08 | Can the agent predict pixels without object labels? | [sense.py](sense.py) | [Frame errors](sense.csv) |
| 09 | Which object responds to my actions? | [agency.py](agency.py) | [Agency](agency.csv) |
| 10 | Can one agent infer its body, plan and adapt from the screen? | [integrated.py](integrated.py) | [Closed loop](integrated.csv) |
| 11 | Can curiosity ignore unpredictable noise? | [curiosity.py](curiosity.py) | [Signals](curiosity_lab.csv), [stress test](curiosity_stress.csv), [play](curiosity.csv) |
| 12 | Is this a noisy observation or a return to a familiar regime? | [meta.py](meta.py) | [Signals](meta_lab.csv), [play](meta.csv) |
| 13 | Can two probes reveal a familiar function in a new shape? | [concepts.py](concepts.py) | [Transfer](concepts.csv) |
| 14 | Can familiar transformations explain an unseen rule? | [compose.py](compose.py) | [Composition](compose.csv) |
| 15 | Can interventions reveal a compact acceleration law? | [discover.py](discover.py) | [Discovery](discover.csv), [validation](discover_audit.csv) |
| 16 | Can a search process build and reuse nonlinear expressions? | [expand.py](expand.py) | [Search and transfer](expand.csv) |
| 17 | Can a bounded library of past expressions reduce sampling? | [continual.py](continual.py) | [Continual learning](continual.csv) |
| 18 | When should the agent trust a prediction or collect more data? | [reflect.py](reflect.py) | [Decisions](reflect.csv), [trace](reflect_trace.csv), [matched budgets](reflect_shuffle.csv) |
| 19 | Can an agent choose goals from local experience and abandon a failed goal? | [goals.py](goals.py) | [Goal selection](goals.csv) |
| 20 | Can an agent survive changing controls and supply outages? | [organism.py](organism.py) | [Living island](organism.csv) |
| 21 | Can selection improve survival on unseen islands? | [evolve.py](evolve.py) | [Populations](evolve.csv), [paired control](evolve_twins.csv) |
| 22 | Do observation and accurate reporting help competitors survive? | [social.py](social.py) | [Shared islands](social.csv), [paired differences](social_pairs.csv) |
| 23 | Does remembering individual partners favor reciprocal sharing? | [reciprocity.py](reciprocity.py) | [Encounters](reciprocity.csv), [paired differences](reciprocity_pairs.csv) |
| 24 | Does needing a partner favor sharing energy? | [interlock.py](interlock.py) | [Power exchange](interlock.csv), [paired differences](interlock_pairs.csv) |
| 25 | Can agents agree on the meanings of arbitrary signals? | [signals.py](signals.py) | [Trials](signals.csv), [learning](signals_learning.csv), [paired differences](signals_pairs.csv) |
| 26 | Can a three-symbol message describe a new combination? | [grammar.py](grammar.py) | [Results](grammar.csv), [generations](grammar_learning.csv), [messages](grammar_messages.csv), [differences](grammar_pairs.csv) |
| 27 | Can agents act on a message, check it and agree on a charging site? | [rendezvous.py](rendezvous.py) | [Missions](rendezvous.csv), [choices](rendezvous_choices.csv), [differences](rendezvous_pairs.csv) |
| 28 | Can two agents negotiate roles and revise a failed plan? | [bargain.py](bargain.py) | [Tasks](bargain.csv), [training](bargain_learning.csv), [differences](bargain_pairs.csv) |
| 29 | Can a planner combine new moves with remembered sequences and recover from a blocked route? | [synthesis.py](synthesis.py) | [Tasks](synthesis.csv), [differences](synthesis_pairs.csv) |
| 30 | Can carriers learn passage rules by trying marked paths and apply them on new maps? | [rules.py](rules.py) | [Tasks](rules.csv), [practice](rules_learning.csv), [differences](rules_pairs.csv) |
| 31 | Can changing one feature distinguish a cause from a correlated cue? | [causes.py](causes.py) | [Rules](causes.csv), [trials](causes_learning.csv), [tasks](causes_tasks.csv), [differences](causes_pairs.csv), [additional checks](causes_check.csv) |
| 32 | Can a learner distinguish sensor errors from a change of rules? | [doubt.py](doubt.py) | [Runs](doubt.csv), [trace](doubt_trace.csv), [calibration](doubt_calibration.csv), [differences](doubt_pairs.csv) |
| 33 | Can past errors teach a model when to change learning strategies? | [strategy.py](strategy.py) | [Runs](strategy.csv), [weights](strategy_trace.csv), [differences](strategy_pairs.csv) |
| 34 | Can selection and mutation improve the way learners combine predictions? | [forge.py](forge.py) | [Runs](forge.csv), [ancestry](forge_search.csv), [progress](forge_progress.csv), [differences](forge_pairs.csv) |
| 35 | Can an arithmetic expression evolve into a useful weight update? | [formula.py](formula.py) | [Runs](formula.csv), [formulas](formula_search.csv), [progress](formula_progress.csv), [differences](formula_pairs.csv) |
| 36 | Can a network drop connections and still predict accurately? | [wiring.py](wiring.py) | [Runs](wiring.csv), [networks](wiring_search.csv), [pruning](wiring_pruning.csv), [differences](wiring_pairs.csv), [timing](wiring_timing.csv) |
| 37 | Can uncertainty guide where to spend extra computation? | [routing.py](routing.py) | [Runs](routing.csv), [allocation](routing_trace.csv), [differences](routing_pairs.csv), [timing](routing_timing.csv) |
| 38 | Do self-selected exploration goals help with later requests? | [frontier.py](frontier.py) | [Runs](frontier.csv), [exploration](frontier_exploration.csv), [goals](frontier_goals.csv), [progress](frontier_progress.csv), [differences](frontier_pairs.csv) |
| 39 | Can route knowledge teach an agent which goals to pursue? | [motive.py](motive.py) | [Maps](motive.csv), [choices](motive_choices.csv), [tasks](motive_tasks.csv), [models](motive_models.csv), [training](motive_training.csv), [differences](motive_pairs.csv) |
| 40 | Can past requests improve exploration when demand shifts? | [utility.py](utility.py) | [Maps](utility.csv), [tasks](utility_tasks.csv), [progress](utility_progress.csv), [differences](utility_pairs.csv) |
| 41 | When should the agent compare and switch exploration strategies? | [selector.py](selector.py) | [Decisions](selector.csv), [tasks](selector_tasks.csv), [summary](selector_summary.csv), [differences](selector_pairs.csv) |
| 42 | Can the agent learn its own strategy selection rules? | [induction.py](induction.py) | [Trees](induction_models.json), [pruning](induction_pruning.csv), [paths](induction_paths.csv), [decisions](induction.csv), [tasks](induction_tasks.csv), [summary](induction_summary.csv), [differences](induction_pairs.csv) |
| 43 | Can one agent learn to play from pixels and feedback? | [play43.cmd](play43.cmd) | [Rounds](play43.csv), [summary](play43_summary.csv), [differences](play43_pairs.csv) |
| 44 | Can it find its paddle and recover from reversed controls? | [play44.cmd](play44.cmd) | [Rounds](play44.csv), [summary](play44_summary.csv), [differences](play44_pairs.csv) |
| 45 | Can it discover which final gap earns a win? | [play45.cmd](play45.cmd) | [Rounds](play45.csv), [summary](play45_summary.csv), [differences](play45_pairs.csv) |
| 46 | Can it generate a sequence of key presses? | [play46.cmd](play46.cmd) | [Rounds](play46.csv), [summary](play46_summary.csv), [differences](play46_pairs.csv) |
| 47 | Does learned memory survive a restart? | [play47.cmd](play47.cmd) | [Rounds](play47.csv), [summary](play47_summary.csv), [differences](play47_pairs.csv) |
| 48 | When does transfer between games help or hurt? | [play48.cmd](play48.cmd) | [Rounds](play48.csv), [summary](play48_summary.csv), [differences](play48_pairs.csv) |

## Learning to play from the screen

Run **play43.cmd** to start without memory or **play48.cmd** to see transfer. On other platforms use **python playlab.py --phase 48 --watch**. The [learner](apprentice.py) receives a 160 × 160 image at each step. It knows the lane geometry, three available keys, round duration and how to read the result light. It infers which paddle it controls, what the keys do, where a hidden token will arrive and which final distance earns a win. The [simulator](playfield.py) and [evaluation harness](playlab.py) are separate.

![Twin Dock replay with three paddles, the inferred key map and a planned sequence](play48_preview.png)

Press **1–6** for experiments 43–48. **D** jumps to an example. **M** changes method, **G** switches games and **S** advances to the next seed. Use **Left / Right** for rounds, **B / N** for individual steps, **Space** to play or pause, **R** to replay, **E** to finish and **Esc** to exit. Colors and outlines marking the predicted lane and controlled paddle are added after the agent sees the image. Lane numbers start at zero.

Press **P** to train and save 16 rounds, or run **python playlab.py --practice 32**. Practice alternates Catch and Ring every 16 rounds. It resumes from the local **play_memory.json** and saves after each completed round. The benchmark and normal replays use separate, reproducible sessions. **python playlab.py** rebuilds all six experiments. Add **--phase 48** for just one.

Twin Dock requires consecutive successes on two gates. The controls work on alternate steps. In the first eight pairs per session, carrying memory over from Catch and Ring raised success from 26.95% to 85.94% when motion was unchanged. When the token accelerated out of sight, the same memory reduced success from 19.14% to 3.91%. Replacing contradicted predictions raised it to 31.64%. These tests cover related games with shared visual conventions and deterministic motion.

## Learning strategy rules

Run **induction.cmd** or **python induction.py --watch**. A decision tree learns when to follow recent demand, favor the opposite side or ignore regional demand. It learns from 4,320 maps logged in experiment 41. A separate 1,440 maps guide pruning. The frozen tree uses up to twelve past maps to select one strategy before any current requests appear.

![A learned branch chooses the opposite side when six maps favor one side but twelve are balanced](induction_preview.png)

Press **D** for a correctly anticipated switch and **F** for a false alarm on the same branch. **C** compares the pruned tree with the hand-written rule on the same map. The chart shows past demand. East is above the line and west is below. **H** in a path means the test exceeded its cutoff and **L** means it did not. Use **M** for models, **T** for scenarios, **G** for streams, **B / N** for adjacent maps, **Space** to pause or play, **E** for the end, **R** to restart and **Esc** to close.

When demand switched every six maps, the learned tree completed 81.52% of requests and the hand-written rule completed 76.41%. With intervals varying from three to nine maps, the rates were 75.64% and 75.87%. Run **python induction.py** to rebuild the trees from [the experiment 41 task log](selector_tasks.csv) and evaluate them on fresh maps.

## Choosing when to switch

Run **selector.cmd** or **python selector.py --watch**. Before exploring each map, the agent chooses whether to ignore recent demand, follow it or favor the opposite side. It keeps separate scores for repeating, alternating and unclear destination patterns. It tries both alternatives on the same map when a pattern is new, performance drops to four wins or fewer, or a comparison is overdue.

![The selector switches to the opposite side after observing higher scores for that strategy during alternating demand](selector_preview.png)

Press **D** to see the switch on map 22. **B** shows the comparison that prompted it. **N** moves forward. Past scores are estimated wins out of eight before the current map. A dash in the last column means the strategy was not evaluated. Dots mark maps with extra comparisons. **M** changes method, **T** changes scenario and **G** advances to the next stream. **E** jumps to the end, **Space** pauses or plays, **R** restarts and **Esc** closes the viewer.

In mixed conditions, selective comparison solved 75.93% of 15,360 requests. Comparing on every map reached 76.35%. Selective comparison used 44.9% fewer exploration runs. A hand-written rule based on the last two destination patterns reached 77.68% without extra runs. On maps with unpredictable demand, the highest observed success rate came from ignoring regional demand. Run **python selector.py** to regenerate the measurements.

## Adjusting exploration rewards

Run **utility.cmd** or **python utility.py --watch**. On each new map the agent explores for 36 moves before seeing eight requests. It can replay each request twice, omitting west or east door records in turn. The change in wins adjusts the bonus for testing doors on that side of the next map.

![Omitting east door records reduces successes from six to four and increases the next east bonus](utility_preview.png)

Press **D** for the eighth map in the third stream. The agent still favors the west after demand moves east. Removing east records costs two wins, so the east bonus takes the lead on the next map. Press **N** to see it. The chart shows the east bonus minus the west bonus. **B / N** step between maps, **M** changes policy, **T** changes scenario, **G** advances the stream and **E** jumps to the end. **Space** pauses or plays, **R** restarts and **Esc** closes the viewer.

Across 4,608 requests with shifting demand, using recent destination frequencies alone reached 79.51% success. Adjusting rewards by measured gains reached 75.09%, compared with 74.70% for the fixed experiment 39 model. The frequency rule needed no extra replays. With uniformly distributed requests, the fixed model had the highest observed success rate. Run **python utility.py** to regenerate the results from [the first saved model](motive_models.csv).

## Learning goal values

Run **motive.cmd** or **python motive.py --watch**. The agent learns six weights for choosing goals. Its training score counts room pairs whose shortest distance is known with certainty. A verified route qualifies if opening every untested door would leave its length unchanged. Training uses only the doors tried during exploration. The two-stop requests are reserved for evaluation.

![Two competing goals after a blocked door, with the learned scores for retrying room 28 or switching to room 19](motive_preview.png)

Press **D** to see a retry and **F** to see a switch on the same map. The gold path shows the next plan. **E** reveals how many of 16 requests the agent completed after exploring. **M** changes the policy, **G** advances the map and **T** switches between ordinary maps and trees with a unique path between any two rooms. **B / N** step backward and forward, **Space** pauses or plays, **R** restarts and **Esc** closes the viewer.

On 128 new ordinary maps, the first trained model certified 154.22 room pairs on average, compared with 123.00 for the fixed retry rule from experiment 38. It completed 72.85% of requests, close to the 73.14% obtained by simply rescoring after failure. Three independent training runs produced success rates from 65.14% to 72.85%. Run **python motive.py** to retrain all three models and regenerate the measurements.

## Self-directed exploration

Run **frontier.cmd** or **python frontier.py --watch**. The agent has 36 moves to explore before it learns which two rooms to visit in order. It scores possible discoveries and shortcuts using hand-written rules. It learns which doors work by trying them.

![A blocked door from room 28 to room 35 prompts a new route through rooms 27 and 34](frontier_preview.png)

Press **D** to see a blocked door, then **N** three times to follow the detour. Press **T** and **E** to see the result of the first map's third request with the full exploration memory. Press **C** and **E** to try the same request from an empty map. Both trials start in room 18. Use **Left / Right** to switch requests, **M** to change policy and **G** for the next map. **B / N** step backward and forward, **Space** plays or pauses, **R** restarts and **Esc** closes the viewer.

Across 128 new maps and 2,048 requests, the agent completed 70.80% with both open and blocked doors in memory, 62.89% with blocked doors alone, 46.78% with open doors alone and 30.62% with no initial memory. It recovered 140 of 184 goals after trying other entrances. The test found no clear advantage to prioritizing those detours over selecting a fresh goal.

## Routing a fixed compute budget

Run **routing.cmd** or **python routing.py --watch**. Eight tasks share four slots for extra computation each round. A blue dot is the base learner, and each green pair marks two additional learners. The base and final forecasts show the probability that B can pass. An asterisk marks a changed decision. The true carrier is shown only to the viewer.

Press **D** for a correction on task 6 in round 60. Use **M** to change the allocation method, **G** for another set, **B/N** to step, **E** for the end, **Space** to pause and **R** to replay.

![At round 60, the extra learners change the prediction on task 6 from B to A.](routing_preview.png)

Across 512 test tasks the difficulty rule reached 77.50% accuracy, random allocation reached 76.69%, and a fixed pair reached 77.44%. All three used the same number of learner updates. The routing overhead made the conditional implementation slower than the fixed pair on this CPU. **python routing.py --timing** repeats the timing measurement.

## Searching for smaller networks

Run **wiring.cmd** or **python wiring.py --watch**. Press **D** to see three learners share two paths into a prediction. Press **R** to replay the pruning steps or **Left/Right** to inspect each change. Use **M** to compare architectures, **G** for another set and **Space** to pause.

![Learner 1 contributes both directly and through a mixer with learner 5. The network runs three of the six learners.](wiring_preview.png)

The search can connect learners to the output directly or through up to two intermediate mixers. It scores the prediction of noisy readings and charges for active learners and connections. Across 512 test tasks, pruning reduced mean active learners from 3.89 to 3.20. Accuracy rounded to 78.11% for both networks. Exhaustive search over 177 direct networks used 2.94 learners on average and reached 78.22%.

Run **python wiring.py --timing** to repeat the local speed measurement. The reported times include all 96 rounds for eight tasks in a batch. They exclude training, search and display work, and vary by hardware and system load.

## Evolving update formulas

Run **formula.cmd** or **python formula.py --watch**. Press **D** for the first set's winning expression. The table shows how each learner's current weight and prediction for the observed sensor reading produce its next weight. Use **Left/Right** for generations, **B/N** to step through readings, **M** to compare searches, **T** for another task, **G** for another set, **Space** to pause and **R** to replay.

![Formula 77 gives all six learners a small weight boost before multiplying by the probability assigned to the reading.](formula_preview.png)

The search recombines arithmetic expressions and rejects invalid updates. The winning formulas reduced mean Brier score from 0.15212 in the first generation to 0.14868 in the eighth on 512 held-out tasks. Random expression search scored 0.14896. The paired interval includes zero. Tuning the experiment 34 update on the same six learners scored 0.14749, the lowest error in this comparison.

We kept the formulas fixed for [512 fresh test tasks](formula_transfer.csv). The evolved formulas scored 0.14988 and the experiment 33 selector scored 0.14832. The [paired comparisons](formula_transfer_pairs.csv) again showed an improvement over the first generation and no clear advantage over random search.

## Evolving learning strategies

Run **forge.cmd** or **python forge.py --watch**. Press **D** to see the first set's final leader. Use **Left/Right** to revisit earlier generations, **M** to compare searches, **T** to change the test task, **G** for the next set, **Space** to pause and **R** to replay. The upper chart tracks training loss. The lower chart shows how the current leader changes the weights of its four components on a held-out task.

![Candidate 72 combines components 7, 10, 17 and 18. The white line marks the midpoint of test task 5.](forge_preview.png)

Each candidate combines four learners and a rule for updating their weights. The search ranks candidates by how well they predict noisy readings. After eight generations, mean Brier score on 512 test tasks fell from 0.15040 for the first batch's winner to 0.14824. Random search with the same evaluation budget scored 0.14880, and the experiment 33 selector scored 0.14819. The paired intervals do not establish a clear advantage over either method.

## Learning to select strategies

Run **strategy.cmd** or **python strategy.py --watch**. Six learners see the same noisy readings. They differ in how much old evidence they retain and how often they expect a sensor error. A trained selector estimates how well each will predict upcoming readings. It gives higher weights to learners with lower expected losses.

Press **D** to see the weights across a full run. Use **J** for round 49, **E** for the end, **M** for other methods, **Left/Right** for another task, **G** for another set, **B/N** to step, **Space** to pause and **R** to replay.

![The six colored bands show how the selector shifts weight toward faster forgetting after the noise and rule replacement rates increase.](strategy_preview.png)

Across 512 test environments, the learned blend had a mean Brier score of 0.14880, where lower is better. Sticking with the training winner scored 0.15472. When environmental rates stayed constant, Bayesian averaging scored better than the learned blend. When the rates changed, the learned blend did better overall. The six strategies and the training objective were predefined. Training uses only noisy feedback.

## Uncertain readings

Run **doubt.cmd** or **python doubt.py --watch**. Press **D** to see the learner replace rule 3 with rule 28. Press **J** to revisit the first changed round and **N** to step forward. **C** switches to the paired stable world with the same sensor noise. Use **M** for other methods, **Left/Right** for another pair, **B** to step back, **Space** to pause and **R** to replay.

![After a change in round 50, additional checks help the learner adopt rule 28 in round 60.](doubt_preview.png)

The learner starts with 164 possible passage rules. Readings flip independently with a known probability of 10%. When no rule has at least 80% posterior probability, the learner can run one extra test, up to 24 per run. The graph shows the leading rule's probability after each round in green and prediction accuracy across 64 settings before each reading in blue.

Across 128 changing worlds, adaptive checks confirmed the new rule within 20 rounds in 109 cases. A fixed schedule did so in 72 cases and no extra checks in 33. Confirmation required three consecutive rounds assigning at least 80% probability to the true rule. In the first 20 rounds after the change, the adaptive method misclassified 134 of 2,292 clean readings as errors.

## Testing causes

Run **causes.cmd** or **python causes.py --watch**. Press **D** to see a single change to Bars switch passage from B to A. Four candidate rules become two. Press **N** to see the next intervention isolate the rule. **F** compares with observations alone, **H** opens an unresolved case and **M** cycles through all four methods. Use **Left/Right** for other sets, **Space** to pause, **B** to step back and **R** to replay.

![Changing Bars alone switches the carrier. The surviving two rules disagree on whether Arc or Tile matters.](causes_preview.png)

Two of six binary features control which carrier can pass. During observation, two other features copy them perfectly. After six shared observations, the learner can flip one feature at a time to split the remaining predictions. It tests five additional settings. On 1,024 maps where the copies diverged, targeted experiments solved 734 deliveries and observation alone solved 534. On maps where the copies stayed aligned, both solved 682 of 1,024.

Targeted experiments isolated the exact rule in all 128 main sets and 4,058 of 4,096 additional sets. This is a deterministic simulator with a predefined family of 164 possible rules. The 38 unresolved cases in the additional check show the limits of the trial budget.

## Learning travel rules

Run **rules.cmd** or **python rules.py --watch**. Each path has one of six numbered markings. Watch two carriers try moves on a practice map, then deliver a battery on a different map. Each cell in the table records what happened when that carrier tried that marking.

Press **D** to pause just after B fails to move from 10 to 6. Press **N** to step through the detour or **Space** to play. **F** switches between updating the rules and keeping the practice table fixed, restarting at the first delivery action. **T** skips practice. **M** cycles through methods, **Left/Right** change tasks, **G** changes sets and **R** replays.

![B learns that marking 1 blocks its movement. A can still traverse paths with the same marking.](rules_preview.png)

With ten practice moves, targeting unknown rules solved 1,110 of 2,048 deliveries, compared with 1,065 after a random walk. The two methods averaged 0.58 and 1.08 failed moves per delivery. With complete access information, 1,151 deliveries were possible within 16 actions. The planner knows that each carrier's access depends on the marking. It learns the twelve table entries through observation.

## Plan synthesis and repair

Run **synthesis.cmd** or **python synthesis.py --watch**. Press **D** to watch A discover a blocked link, take a detour and hand the battery to B. Gold dots trace planned moves. Gold underlines mark actions taken from memory. Use **Left/Right** to change tasks, **M** to switch methods, **G** for the next set, **Space** to pause, **N** to step and **R** to replay.

![After link 6–7 fails, A plans to travel via 10 and 11. The last three actions come from memory.](synthesis_preview.png)

A central A* planner controls both agents using hand-coded action rules. It can try remembered endings at intermediate states, checking each action against the current map. With 16 actions and 240 model calls per task, this solved 1,127 of 2,048 held-out tasks (55.03%). Fresh search solved 1,027 (50.15%). Trying stored sequences only at the start solved four. Of 314 tasks where the planner using memory hit a blocked link, it recovered on 197. The experiment measures reuse of action sequences under a search budget. The planner already knows how each action works.

## Joint planning

Run **bargain.cmd** or **python bargain.py --watch**. Each agent knows its own energy costs. It proposes a station, a pad assignment and who acts first. Both proposals must match to attempt a charge. The display shows both private views and replays successful plans. Use **Left/Right** to change tasks, **M** for controls, **G** for another team, **Space** to pause, **N** to step and **R** to replay.

![In task 8, Hill fails and the agents agree on Cave with A on the left and acting first.](bargain_preview.png)

Across 64 independently trained teams on 8,192 new tasks, the learned policy succeeded in 35.13% of cases. Disabling the memory of rejected and failed plans reduced success to 22.40%. A hand-coded ranked negotiation rule scored 33.72% overall and did better during outages. The agents use a shared, learned scoring rule over 16 predefined proposals. Negotiation uses exact plan IDs so language errors are excluded.

## Rendezvous

Run **rendezvous.cmd** or **python rendezvous.py --watch**. A scout and an operator must reach the same charging station and perform complementary tasks. The operator sees the learned message and can inspect a station on arrival. Only the viewer gets the full map overlay. Press **C** for two offers, **M** to compare conditions, **Left/Right** to change cases, **G** for the next team, **Space** to pause, **N** for one step and **R** to replay.

![The operator at Lake checks the station and changes Charge to Move with one step left](rendezvous_preview.png)

On the 2,048 held-out cases from experiment 26, teams completed 85.11% of single-target missions with learned messages and local inspection, versus 36.23% with local search alone. In a separate 12-step task, the scout offered two sites. Success was 70.56% with the operator's reply and 40.87% with a reply from a different case. The message models were frozen. Routing, inspection, site selection and the charging rules were hand-designed.

## Message structure and translation

Run **grammar.cmd** or **python grammar.py --watch**. Each team learns to describe a place, action and state using three symbols from a four-symbol alphabet. Training includes 48 combinations. The other 16 are reserved for testing. Press **Left/Right** to change the example, **M** to toggle the penalty on connections between fields and symbol positions, **E** to vary the number of translation examples, **G** for the next pair of teams and **R** to reset.

![Team A sends ABD for Dock, Wait, Low. Team B reads it correctly after translation to CBC.](grammar_preview.png)

Across 128 independent pairs, the fifth generation decoded 65.48% of new combinations exactly with the penalty and 16.06% without it. The model favors simple mappings but assigns no particular order. Team B decoded 1.42% of team A's messages directly and 45.31% after fitting a translator on 32 paired examples. This is a fixed-length communication task with structured inputs and a shared training objective. It does not establish the spontaneous emergence of natural grammar.

## Signal lab

Run **signals.cmd** or **python signals.py --watch**. Only the sender sees the correct switch and the privately assigned plan to share or keep the energy. Each pair can use one of four initially unlabelled signals. The table shows what was sent, what arrived and how the listener responded. The chart tracks the standard group's accuracy across generations. The matrix counts how many agents prefer each signal for each situation.

![Group 1 uses B for the right switch whether the sender plans to share or keep the energy](signals_preview.png)

After a pilot with 128 groups, we tested 256 fresh groups. Fifth-generation listeners identified the switch with 97.56% accuracy within their group and 48.62% with independently trained senders. Predicting a split reached only 57.15% within the group. Five generations of uninterrupted practice by the original agents gave 99.53% switch accuracy. The experiment demonstrates a learned convention in a two-switch task. Plans were sampled by the simulator and violations were scripted.

Press **Space** to pause, **N** to step, **M** to compare conditions, **T** to inspect trust, **Left/Right** to change trials, **G** to change groups and **R** to replay.

## Power exchange

Run **interlock.cmd** or **python interlock.py --watch**. At each station, one agent can spend 2 energy to release 16 to a partner. The recipient can keep all 16 or return 8. The two groups swap roles each round. Press **T** to switch between energy and private trust scores. **Space** pauses, **N** steps once and **M** replays the same trial up to the current round under another condition. Use the arrow keys for other trials, **G** for the next group and **R** to restart.

![Four stations with two successful exchanges and two idle switches in round nine](interlock_preview.png)

After a 128-group pilot, we evaluated 256 new groups. In the two-person environment, survival after 12 generations of selection reached 36.07% versus 25.56% for random breeding. The share of available station rounds with both a press and a return was 17.14% versus 17.88%. Selection improved survival without a clear increase in completed exchanges. In the same environment, forcing an equal split raised survival to 45.39%. Only survival time and remaining energy affected reproduction.

## Partner memory

Run **reciprocity.cmd** or **python reciprocity.py --watch**. Eight agents meet on four successive islands. Each matrix row shows one agent's trust in the agents named across the top. A negative score suppresses that sender's vote. A later local check can restore trust. M changes the condition and replays the series. Right finishes the current island, G loads the next group, R restarts, Space pauses and N advances one step.

![Agent 3 verifies two reports from agent 5 and restores its trust score from minus two to zero on the third island](reciprocity_preview.png)

In 192 new groups following a 64-group pilot, survival selection produced 33.09% survival versus 33.17% for random breeding. In 170 of 5,376 possible pairs under selection, both agents sent each other previously unknown information that the recipient later verified as correct. Random breeding yielded 162 such pairs. The results give no clear evidence that selection favored reciprocity. The trust update rule was fixed. Sending probabilities and accuracy could evolve without any reward for helping.

## Shared island

Run **social.cmd** or **python social.py --watch**. Eight agents compete for limited refills. M cycles through eight conditions on the same map. Right advances to the next held-out map, R restarts, Space pauses and N steps once. Only the viewer sees the complete map labels and the accuracy of every report.

![Eight agents sharing an island with a public report log](social_preview.png)

In 64 runs of four unseen maps, observing nearby station use raised survival from 22.4% to 34.4% with radio off. Broadcasting every result accurately also gave 34.4%. Inverting every report gave 30.7%. Selection and random breeding both yielded 33.5% survival. We found no clear increase in accurate sharing under selection. Reporting and trust rules were programmed. Only the probabilities of speaking and telling the truth evolved.

## Generations

Run **evolve.cmd** or **python evolve.py --watch**. Eight agents explore independent copies of one island. Press M to restart with another breeding policy, Right to finish a generation, Space to pause and R to restart. Each card shows energy and fitness. Gold outlines mark parental hints. The last round tests a new map without hints.

![Eight descendants exploring the second generation](evolve_preview.png)

Across six runs with four unseen islands each, 300-step survival was 143/192 for founders, 139/192 for random reproduction, 158/192 for selection and 171/192 for selection with parental hints during training. The last policy beat selection alone in two runs and tied in four. In 288 same-map training pairs, hints saved seven agents and cost three lives. These small experiments use hand-designed traits and fitness. Agents do not compete for resources.

## Living island

Run **organism.cmd** or **python organism.py --watch**. Three numbered tracks move on a partially observed island. The agent must identify its own track, learn the motor mapping, find energy, plan fallback routes and reconsider old observations. Its input is a set of anonymous positions and local sensors. The display is for the viewer.

![The island agent has inferred body 3 and is returning to verify an old observation](organism_preview.png)

The main run saves to organism_memory.json every 50 actions and on exit. **Space** pauses. **Right** previews another map and **M** compares policies from the start of the current map. **S** explicitly replaces the main save with the current run. **Esc** exits without overwriting the main run from a preview. When energy runs out, start another map with **Right** and press **S** to keep it.

On 50 maps the integrated policy survived 640 actions in 48 cases and visited 84.3% of walkable cells on average. Keeping stale signal memories yielded 49 survivors but lower coverage. Each benchmark starts fresh. No checkpoint or external account is needed.

## Goal selection on a partially observed island

Run **goals.cmd** or **python goals.py --watch**. Press **M** to switch policies on the same map, **R** to replay, **Right** for another map, **Space** to pause or **Esc** to exit.

![The agent abandons an exhausted station and plans a six-step route to an alternative supply.](goals_preview.png)

There is no assigned destination. The agent sees its current cell and immediate neighbors, learns which stations replenish energy and proposes destinations for sampling, exploration or recovery. The initial supply fails after 100 steps. Only the viewer sees the outage notice. The agent must visit and sample the station to detect failure.

On 100 outage maps, retiring a failed goal led to 98 survivors versus 15 when failed supplies stayed in memory. A fixed energy reserve also yielded 98 survivors. Skipping repeat investigations kept all 100 alive but identified only 1.99 of 12 signals on average, versus 11.77 for the adaptive policy. The drives and priorities are designed by the experimenter. Destinations and routes are selected online.

## Learning when to ask for more observations

Run **reflect.cmd** or **python reflect.py --watch**. Press **Space** to reveal the independent evaluation, **Right** for another world and **Esc** to exit. The demo loads the fitted reliability model from reflect_weights.json and saves its own expression library in reflect_memory.json.

![The agent collects 48 observations before accepting a cubic model. The independent error is shown after the decision.](reflect_preview.png)

A logistic model estimates the probability of achieving extrapolation RMSE below 0.15. It is trained on 304 simulated worlds and tested on 304 different worlds from the same families. The agent chooses between a fresh fit and a memory-enabled fit, stopping at 80% estimated success or 48 observations. It succeeded on 223 of 304 tasks (73.4%). Shuffling the same sample budgets across tasks averaged 64.4%. Of 232 high-confidence predictions, 36 still missed the target. The benchmark is a reliability experiment on simulated regression tasks.

## Continual learning across simulated worlds

Run **continual.cmd** or **python continual.py --watch**. Press **Right** for the next world, **Space** to toggle automatic progression and **Esc** to exit. The six-entry library persists in continual_memory.json after each world. The benchmark starts each sequence from empty memory and never touches this file.

![A fresh search uses 48 observations. Combining two previously learned terms needs 24 in this example.](continual_preview.png)

Across ten streams of 38 tasks, the agent with memory used 8,256 observations versus 10,464 for a fresh search that could also fit two nonlinear terms. The share of tasks with extrapolation RMSE below 0.15 rose from 52.6% to 66.3%. Most savings came from 80 tasks that explicitly combined recurring subexpressions. Memory also increased error on 73 of 380 tasks. The experiment measures samples, not wall time, and the library allows more candidate fits per step.

## Building expressions from prediction errors

Run **expand.cmd** or **python expand.py --watch**. Use **N** to change the law, **Right** for another seed, **M** to toggle transfer from a related world, **S** to toggle 12 or 48 observations and **R** to replay.

![Expression search builds a nonlinear acceleration term in three rounds. The curve shows a slice through the model and the simulator.](expand_preview.png)

The search starts with a linear model, generates expressions from addition, multiplication, sine and hyperbolic tangent, and prunes terms using validation error and a complexity cost. The displayed outer error uses independent points outside the training range. It never guides the search.

With 48 observations, median outer RMSE on the nested law was 0.022 for the expanded search versus 1.241 for early pruning. For a cubic law the fixed polynomial baseline was more accurate (0.039 versus 0.093). Reusing a related expression helped 41 of 180 small-sample comparisons and hurt 9. The remaining 130 were ties. The search uses a predefined operator set and can add one nonlinear correction to a linear model.

## Discovering an equation in a simulated world

Run **discover.cmd** or **python discover.py --watch**. Press **N** to change the world, **Right** to change the seed, **R** to replay, **Space** to pause or **Esc** to exit.

![Observed acceleration and the fitted formula in a cubic world, with the predicted and true position curves over 40 steps](discover_preview.png)

The agent selects ten combinations of position, velocity and control, observes acceleration and fits sparse polynomial models. On 60 noisy worlds, it recovered the correct terms in 60 cases after seven adaptive experiments versus 50 with random experiments. Coefficients are estimates.

When a cubic term was missing from the search space, a wrong formula could receive nearly all of the posterior weight. Six additional checks triggered expansion in 67 of 100 new cubic worlds. All 67 recovered the correct terms. The remaining 33 illustrate the limits of the threshold and the predefined formula library.

## Compositional inference and planning

Run **compose.cmd** or **python compose.py --watch**. **N** changes the task type, **D** switches between search depths three and four on the same task, **Right** advances, **Space** pauses and **Esc** exits.

![Three visual probes identify the hidden sequence D, D, E. The agent then plans a three-step path using X, A, A.](compose_preview.png)

The agent learns five transformation tables from image pairs. It enumerates possible sequences, selects three informative inputs, then predicts the remaining 13 outputs. A separate planner searches for a path of at most four actions using A, B and the inferred rule X.

For four-rule tasks, increasing search depth from three to four improved held-out accuracy from 8.38% to 99.72%. It also reduced the rejection rate for unrelated rules from 96% to 78%. The composition operator and the search limit are supplied by the experimenter. See the [Korean methods and controls](EXPERIMENTS.ko.md).

## Concept transfer

Run **concepts.cmd** or **python concepts.py --watch**. Press **N** to switch between familiar and unseen action rules, **Right** for another object, **Space** to pause, or **Esc** to exit.

![Two observed responses narrow the candidate set to one. A new grid task tests the six remaining actions.](concepts_preview.png)

The agent clusters objects by the directions they move when probed. It chooses two keys whose outcomes best distinguish the learned patterns. In 30 generated worlds, two active probes predicted the six remaining key effects with 100% accuracy for new shapes following familiar rules, 89.49% under noisy probes and 26.39% for entirely new rules. The last condition is near the four-direction chance level. The result demonstrates retrieval of familiar behavior from limited evidence. It does not demonstrate discovery of arbitrary unseen rules.

In a separate grid task, probed keys are unavailable. The agent reached 249 of 360 familiar-rule goals. The remaining 111 were unreachable with the available keys even with a perfect model.

## Adaptive learning rates and context recall

Run **meta.cmd** or **python meta.py --watch**. Controls reverse after 400 moves and return after 800. The display shows the update rate, estimated precision and number of recalls. The agent observes its own commands and screen changes. The switch schedule is available only to the simulator and evaluator.

In 100 synthetic trials, a two-observation change detector switched incorrectly in 21 noisy trials. Requiring a match to a stored context for that fast switch reduced this to one trial. Reusing the stored estimate had little additional effect over using memory just to recognize a match. Both variants averaged 149 points across ten games. The update and retrieval rules are hand-designed.

## Curiosity and unpredictable noise

Run **curiosity.cmd** or **python curiosity.py --watch** to see the agent explore its motor responses. The display shows the maximum information bonus in nats and how often it changed a choice. Press Esc to save the episode memory. Each episode re-estimates its action mapping.

In a separate controlled experiment with 24 signal sources, expected information gain identified 99.42% of sources using 89.8 observations on average. The model assumes that each source is constant or uniformly random. Introducing a 5% error rate into the constant sources reduced accuracy to 88.21%. In the game, average scores were 164 with information gain and 165 with the previous 4% random exploration policy. These ten trials per condition show no clear scoring advantage.

## Integrated agent

Experiment 10 combines visual segmentation, action-response regression, spiking motor prediction and a short-horizon planner. Learned motion patterns are indexed by approximate shape and vertical direction. Changes in visible score and lives are associated with recently vanished tracks. Energy and damage objectives, numeric HUD templates and the attribution rules are supplied by the experimenter.

Across ten 1,200-frame trials per condition, the agent with cross-episode memory took 0.2 hits per episode on average, compared with 1.3 when starting fresh. The highest mean score came from the fixed-drive control. The memory run uses one ordered sequence of seeds, so its episodes are dependent. See the [experiment notes](EXPERIMENTS.ko.md) for all six conditions and limitations.

## Which object do I control?

Run **agency.cmd** on Windows or **python agency.py --watch** with the environment active. Three visually identical objects move independently except for the one responding to the agent. The green outline shows the inferred target. The simulator reverses the controls, switches targets and finally disconnects the action signal. The top label shows the experimental condition for the viewer. The observer only receives visual detections and its command history.

[Experiment 09 source](agency.py) · [Results for 20 seeds](agency.csv)

## A result you can reproduce

Experiment 08 learns from 1,000 frames of random movement, then freezes the model and tests six held-out seeds for 300 frames each. The baseline copies the previous frame. Errors count pixels with any RGB mismatch.

| Predictor | Mean wrong pixels per frame, alternate palette |
|---|---:|
| Copy previous frame | 1,450.86 |
| Learned motion without the action signal | 452.94 |
| Learned motion conditioned on the action | 67.19 |

The mean per-seed error reduction against copying was **95.39%**. The simple simulator has a uniform background and mostly rigid motion. Changing the palette preserves the geometry. The model uses hand-designed segmentation, tracking and patch translation. This result measures one-step prediction in this environment. It does not establish general visual understanding or validate the free energy principle.

## Tests and reproduction

With the virtual environment active, run the commands below from the repository root. Tests use SDL dummy drivers. Node.js is only needed to regenerate experiment 01. Benchmark commands overwrite the corresponding tracked CSV files and some starter models.

~~~sh
python -m unittest discover
node bench.js
python spikes.py
python pilot.py
python adaptive.py
python homeostasis.py
python plastic.py
python dream.py
python vision.py
python sense.py
python agency.py
python integrated.py
python curiosity.py
python meta.py
python concepts.py
python compose.py
python discover.py
python expand.py
python continual.py
python reflect.py
python goals.py
python organism.py
python evolve.py
python social.py
python reciprocity.py
python interlock.py
python signals.py
python grammar.py
python rendezvous.py
python bargain.py
python synthesis.py
python rules.py
python causes.py
python doubt.py
python strategy.py
python forge.py
python formula.py
python wiring.py
python routing.py
python frontier.py
python motive.py
python utility.py
python selector.py
python induction.py
python playlab.py
~~~

The repository includes the simulator, starter models and raw measurements. No external game installation, account or GPU is required. Results were collected on Windows with Python 3.14, pygame-ce 2.5.8 and NumPy 2.5.1. Rendering and numerical results can vary by platform.

## 한국어 실행 안내

첫 번째 실험은 내려받은 폴더에서 **index.html**을 열면 됩니다. Windows에서는 위의 PowerShell 명령으로 가상환경을 만든 뒤 **sense.cmd**를 실행하세요. 왼쪽은 실제 화면이고 오른쪽은 예측 화면입니다. 분홍색은 틀린 픽셀, 주황색 사각형은 오차가 가장 큰 영역입니다. 9단계는 **agency.cmd**를 실행하세요. 초록색 테두리는 모델이 조작 대상으로 추정한 물체입니다. 실험별 설계와 대조군은 [한국어 연구 기록](EXPERIMENTS.ko.md)에 정리했습니다.

10단계 통합 모델은 **integrated.cmd**를 실행하세요. 초록색은 자신의 몸으로 추정한 영역, 주황색은 예측한 이동 경로입니다. 600프레임 뒤에 좌우 조작이 바뀝니다. Esc로 종료하면 이동 통계와 사건의 연관성을 저장합니다.

11단계는 **curiosity.cmd**로 실행합니다. 운동 명령에 대한 정보 이득과 탐색 때문에 바뀐 선택 횟수를 표시합니다. 통제 실험과 게임을 모두 재현하려면 python curiosity.py를 실행하세요.

12단계는 **meta.cmd**를 실행하세요. 400번 이동한 뒤 조작 방향이 반전되고 800번 이후 원래 방향으로 돌아옵니다. 학습률과 정밀도, 기억을 불러온 횟수가 표시됩니다.

13단계는 **concepts.cmd**를 실행하세요. N은 기존 규칙과 새 규칙 전환, 오른쪽 화살표는 다음 물체, 스페이스는 일시 정지, Esc는 종료입니다.

14단계는 **compose.cmd**로 실행합니다. N은 과제 전환, D는 같은 문제의 탐색 깊이 변경, 오른쪽 화살표는 다음 문제, 스페이스는 일시 정지, Esc는 종료입니다.

15단계는 **discover.cmd**로 실행합니다. N은 가상 환경 변경, 오른쪽 화살표는 다음 시드, R은 다시 보기, 스페이스는 일시 정지, Esc는 종료입니다.

16단계는 **expand.cmd**로 실행합니다. N은 법칙 변경, 오른쪽 화살표는 시드 변경, M은 이전 표현식 재사용, S는 관측 수 전환, R은 다시 보기입니다.

17단계는 **continual.cmd**로 실행합니다. 오른쪽 화살표로 다음 환경으로 이동하고 스페이스로 자동 진행을 전환합니다. 각 환경의 처리가 끝나면 기억을 저장합니다. Esc로 종료합니다.

18단계는 **reflect.cmd**를 실행합니다. 스페이스로 독립 평가 결과를 공개하고 오른쪽 화살표로 다음 환경에 진입합니다. Esc로 종료합니다.

19단계는 **goals.cmd**를 실행합니다. M은 같은 지도에서 정책 전환, R은 재시작, 오른쪽 화살표는 다음 지도, 스페이스는 일시 정지, Esc는 종료입니다.

20단계는 **organism.cmd**로 실행합니다. 스페이스는 일시 정지, 오른쪽 화살표는 다른 지도 미리 보기, M은 정책 전환, S는 현재 실행을 주 저장 파일로 지정, Esc는 종료입니다.

21단계는 **evolve.cmd**로 실행합니다. M으로 번식 방식을 바꾸고 방향키 오른쪽으로 다음 세대로 넘어갑니다.

22단계는 **social.cmd**로 실행합니다. M은 같은 섬에서 실험 조건 전환, 오른쪽 화살표는 다음 섬, R은 재시작, 스페이스는 일시 정지, N은 한 스텝 진행, Esc는 종료입니다.

23단계는 **reciprocity.cmd**로 실행합니다. 신뢰도 표의 행은 평가하는 개체, 열은 평가받는 개체입니다. M으로 조건을 바꾸면 첫 섬부터 다시 시작합니다. 오른쪽 화살표는 현재 섬을 끝까지 계산하고 다음 섬으로 넘어갑니다. G는 다음 집단, R은 재시작, 스페이스는 일시 정지, N은 한 스텝 진행, Esc는 종료입니다.

24단계는 **interlock.cmd**로 실행합니다. 스페이스로 멈춘 뒤 M을 누르면 같은 회차까지 다른 조건으로 다시 계산합니다. T는 신뢰도와 에너지 전환, 좌우 화살표는 시험 변경, G는 다음 집단, R은 재시작, N은 한 라운드 진행, Esc는 종료입니다.

25단계는 **signals.cmd**로 실행합니다. 첫 집단의 6라운드에서 발신자가 보낸 기호와 수신자가 고른 스위치를 비교해 보세요. 스페이스로 멈추고 M을 누르면 같은 시험에서 신호를 차단하거나 뒤섞을 수 있습니다. T는 신뢰도, G는 다음 집단, 좌우 화살표는 시험 변경, R은 재시작, N은 한 라운드 진행, Esc는 종료입니다.

26단계는 **grammar.cmd**로 실행합니다. 좌우 화살표는 새 조합 전환, M은 연결 비용 유무 전환, E는 번역 예시 수 변경, G는 다음 집단 쌍, R은 초기화, Esc는 종료입니다. 미리보기는 G를 세 번, 오른쪽 화살표를 두 번 누르면 볼 수 있습니다.

27단계는 **rendezvous.cmd**로 실행합니다. C는 지정된 목표와 두 후보 중 선택 전환, M은 조건 비교, 좌우 화살표는 사례 변경, G는 다음 팀, 스페이스는 일시 정지, N은 한 스텝 진행, R은 재시작, Esc는 종료입니다. 첫 사례에서 C를 누르면 두 개체가 호수 충전소를 고르고 현장에서 동작을 수정합니다.

28단계는 **bargain.cmd**로 실행합니다. 첫 팀에서 오른쪽 화살표를 일곱 번 누르면 충전소가 고장난 뒤 다른 계획을 합의하는 8번 과제가 나옵니다. M은 조건 변경, G는 다음 팀, 스페이스는 일시 정지, N은 한 단계 진행, R은 재시작, Esc는 종료입니다.

29단계는 **synthesis.cmd**로 실행합니다. D를 누르면 6번과 7번 사이의 통로가 막혀 우회하는 사례가 나옵니다. 금색 점은 이동 계획, 금색 밑줄은 기억에서 가져온 행동입니다. 좌우 화살표는 과제 변경, M은 조건 비교, G는 다음 세트, 스페이스는 일시 정지, N은 한 행동 진행, R은 재시작, Esc는 종료입니다.

30단계는 **rules.cmd**로 실행합니다. D를 누르면 B가 1번 표식의 통로를 지나지 못한 직후에 멈춥니다. F로 규칙표 갱신 여부를 바꾸고 N으로 한 행동씩 비교해 보세요. T는 연습 건너뛰기, M은 조건 비교, 좌우 화살표는 과제 변경, G는 다음 세트, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

31단계는 **causes.cmd**로 실행합니다. D를 눌러 Bars 하나를 바꾼 결과를 보고 N으로 다음 실험을 진행해 보세요. F는 관찰만 한 경우와 비교, H는 가설이 두 개 남은 사례, M은 실험 방식 변경, 좌우 화살표는 세트 변경, B는 이전 실험, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

32단계는 **doubt.cmd**로 실행합니다. D는 규칙을 수정한 장면, J는 규칙 변경 시점, C는 규칙이 유지되는 짝과의 비교, M은 방법 변경, 좌우 화살표는 다른 환경 쌍, B와 N은 이전과 다음 회차, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

33단계는 **strategy.cmd**로 실행합니다. D로 여섯 전략의 비중이 바뀌는 과정을 확인하고 J로 49회차에 돌아갈 수 있습니다. E는 마지막 회차, M은 방법 비교, 좌우 화살표는 과제 변경, G는 다음 세트, B와 N은 이전과 다음 회차, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

34단계는 **forge.cmd**로 실행합니다. D로 첫 세트의 최종 후보를 보고 좌우 화살표로 세대를 바꿉니다. M은 탐색 방법 비교, T는 시험 과제 변경, G는 다음 세트, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

35단계는 **formula.cmd**로 실행합니다. D로 첫 세트의 77번 공식을 보고 좌우 화살표로 세대를 바꿉니다. B와 N은 이전과 다음 관찰, M은 탐색 방법 비교, T는 시험 과제 변경, G는 다음 세트, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

36단계는 **wiring.cmd**로 실행합니다. D로 시연 구조를 연 뒤 R로 연결을 제거하는 과정을 재생합니다. 좌우 화살표는 이전과 다음 단계, M은 구조 비교, G는 다음 세트, 스페이스는 일시 정지와 재생, Esc는 종료입니다.

37단계는 **routing.cmd**로 실행합니다. D로 60회차의 예측 수정 장면을 보고 M으로 배분 방식을 비교합니다. G는 다음 세트, B와 N은 이전과 다음 회차, E는 마지막 회차, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

38단계는 **frontier.cmd**로 실행합니다. D를 누르고 N을 세 번 누르면 막힌 문을 피해 35번 방에 도착합니다. T와 E로 탐험 기록을 사용한 과제 결과를 확인하고 C와 E로 기록이 없을 때와 비교하세요. 좌우 화살표로 과제를, M으로 탐험 방식을, G로 지도를 바꿉니다. B와 N은 한 걸음 뒤와 앞, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

39단계는 **motive.cmd**로 실행합니다. D는 목표를 유지하는 장면, F는 다른 목표로 바꾸는 장면입니다. E로 탐험을 마친 뒤의 과제 결과를 보고 M으로 전략을 비교하세요. G는 다음 지도, T는 일반 지도와 나무 구조 지도 전환, B와 N은 한 걸음 뒤와 앞, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

40단계는 **utility.cmd**로 실행합니다. D를 누르면 수요가 동쪽으로 옮겨 간 뒤 탐험 점수가 바뀌는 장면이 나옵니다. B와 N으로 이전과 다음 지도를 보고 M으로 전략, T로 수요 변화 방식, G로 실험 묶음을 바꿉니다. E는 마지막 지도, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

41단계는 **selector.cmd**로 실행합니다. D는 22번째 지도의 전략 전환 장면입니다. B로 직전 비교 결과를 보고 N으로 다음 지도를 확인하세요. M은 선택 방식, T는 수요 변화 방식, G는 실험 묶음을 바꿉니다. E는 마지막 지도, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

42단계는 **induction.cmd**로 실행합니다. D는 수요 전환을 맞힌 장면, F는 같은 규칙으로 잘못 예측한 장면입니다. C로 41단계 규칙과 비교합니다. M은 모델, T는 수요 변화 방식, G는 실험 묶음을 바꿉니다. B와 N은 이전과 다음 지도, E는 마지막 지도, 스페이스는 일시 정지와 재생, R은 재시작, Esc는 종료입니다.

43~48단계는 **play43.cmd**부터 **play48.cmd**까지다. 숫자 1~6으로 단계 바꾼다. D는 예시, M은 학습 방식, G는 게임, S는 다음 세션이다. 좌우 화살표로 판을 바꾼다. B와 N으로 한 동작씩 본다. 스페이스는 정지·재생, R은 재시작, E는 마지막 장면, Esc는 종료다.

**P**를 누르면 16판 훈련하고 **play_memory.json**에 저장한다. 다시 누르면 기억을 이어 쓴다. 일반 재생과 본시험은 개인 기억을 건드리지 않는다. 48단계에서 G로 가속 조건을 고른다. M으로 Transfer, Cold, Guard를 비교한다.
