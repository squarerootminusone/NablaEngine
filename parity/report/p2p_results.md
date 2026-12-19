16 December 2026 · Play2Perfect reproduction

# Play2Perfect settings: notes and results

## Stage 1: play

Point| Play2Perfect| Ours| Differences  
---|---|---|---  
**Commands and actuation**| | |   
Finger commands| absolute position, 0.1 filter| absolute position, filter 0.12 per 50 Hz step| none in effect: the same 0.16 s time constant at our 50 Hz  
Arm speed| 0.15 rad/s at full command| 0.5 rad/s on every joint| 3.3 times faster  
Arm servo gains| stiffness 600 to 200, damping 27 to 9| stiffness 600 to 200; damping at a ratio of 0.8 on joints 1 to 4 and 9.75, 9.15, 9.15 on 5 to 7; 80% velocity feed-forward| more damping on joints 1 to 4 (ratio 0.8 against 0.24 to 0.58), and velocity feed-forward  
Arm torque limit| 300 N·m on every joint| 320, 320, 176, 176, 110, 40, 40 N·m| the real arm's limits: 20 N·m more on joints 1 and 2, 124 to 260 N·m less on 3 to 7  
Arm rotor inertia, joint friction, speed limit| 0, 0, 10 rad/s| 0, 0, none| no joint speed limit (theirs never acts)  
Finger servo gains, damping and torque limits| vendor model's values| vendor model's values| none  
Finger torque limit and the gradient| hard limit, PPO does not care| hard limit, zero gradient when hit| our learner gets no gradient from a finger at its limit, which PPO does not need  
Start pose noise on the fingers| 10% of each joint's range| ±0.05 rad on every joint| wider than the four side-to-side joints' range: they start on a limit in about 30% of episodes  
Arm target at the joint range| hard clip| hard clip| none  
Control rate| 60 Hz| 50 Hz| 50 Hz against 60 Hz  
**Reward, goals and success**| | |   
Motion penalty| on joint speed: arm 0.03, hand 0.003| on joint speed: arm 0.03, hand 0.003| rounded below 0.05 rad/s, so it has a slope at rest  
Reward shape| progress since the best so far, plus bonuses| smooth levels: reach, lift, a goal term and the near payment| levels at every step in place of progress records and bonuses  
Keypoints| one fixed size for every tool, largest distance| 12 points on two spheres around the tool in the reward, Play2Perfect's fixed box, largest distance, in the success test| the reward measures the tool on spheres of its own size  
Success test| within 3 cm, 10 steps in total| within 3 cm, 10 steps in total, and the tool within 15° of the goal| the 15° limit  
Goals| first goal anywhere, then a chain of nearby goals| first goal anywhere, then a chain of nearby goals, 10 s each| goals beyond 0.99 m from the shoulder or with the tool in the table are left out  
Chained-goal mode pays nothing for a goal| about 1,000 per goal| about 300 per goal| 300 against about 1,000  
Terminations and the table edge| tool falls off a 0.475 × 0.4 m table| tool falls off a 0.475 × 0.4 m table| the episode also ends when the tool leaves a box of ±0.4 m towards the arm and ±0.6 m sideways  
Grip effort| none| finger effort cost 4, ramped in from 3 to 12 goals per episode (task.w_grip, task.grip_ramp)| Play2Perfect has none  
**Observations and critic**| | |   
Quaternion sign| simulator's quaternion, continuous| simulator's quaternion, continuous| none  
Asymmetric actor-critic| 18 terms, clean: the actor's 10 plus palm and object velocity, timers and trackers; the actor's are noisy and late| the actor's 10 terms, clean: the true, current object pose| Open, not ported: our critic lacks upstream's 8 privileged signals: the palm's velocity; the object's velocity, linear and angular; the largest keypoint distance to the goal; the closest fingertip distance; the lifted flag; episode progress; successes so far; the last reward (the learner feeds actor and critic the same input). Both sides give the critic the actor's own input as well, the usual guard against the known bias of a critic that knows what the actor cannot (it cannot drift far from what the actor knows)  
Memory and object velocity for the actor| LSTM over noisy, delayed inputs| one-frame MLP with its last 4 actions as input, no LSTM| no memory beyond the last 4 actions  
Observation precision| 32-bit, 16-bit after normalising| 16-bit before normalising| arm angles above 1 rad are stored in 7.8 mrad steps  
**Physics and contact**| | |   
Friction| fingertips 1.5, everything else 0.5| 1.0 at the fingertips, 0.5 elsewhere| none in effect: MuJoCo takes a contact's larger value where PhysX averages, so each contact gets theirs  
Contact hardness| rigid| soft model set close to rigid| soft contacts, impedance 0.989 to 0.995 for a tool on the table  
Hand contact settings| none (rigid)| time constant 13.3 ms, contacts start at touch| soft hand contacts; theirs start 2 mm before touching  
Handle shape| capsules| capsules| none  
Table and robot base| table top 0.53 m above the base, base 0.80 m away| table top 0.53 m above the base, base 0.80 m away| none  
Gravity on the robot| off for every link| compensated on arm and palm, fingers feel it| finger links feel gravity, 0.005 to 0.012 rad of sag  
Collision shapes| meshes on hand and arm| fitted capsules and boxes, arm touches only the table| shapes up to 4.2 mm inside the meshes; four knuckle links and the arm do not touch tools  
Solver| PhysX, 8 position iterations at 120 Hz| Newton, 10 iterations at 150 Hz| another solver and rate  
Objects| 1,200 tools, 7 to 539 g| 1,200 tools, 7 to 539 g| none  
**Starts and randomisation**| | |   
Start states| tool dropped at any orientation, hand open and high| tool at rest, fingers pre-bent above it| tool turned only about the vertical, within ±6 cm; arm varied by ±0.05 rad against ±0.2 to 0.3  
Action and observation delay| 0 to 2 control steps each| 0 to 2 control steps each, drawn every step| up to 40 ms against 33 ms (our steps are 20 ms, theirs 16.7 ms)  
Stale and noisy object state| up to 9 steps old, 1 cm and 5° noise| up to 9 steps old, 1 cm and 5° noise| up to 180 ms old against 150 ms. Their noise is the right size while the tool is in view; neither models fingers hiding it, and we won't  
Pushes on a lifted tool| 20 N and 2 N·m per kg, at random| 16.7 N/kg and 1.67 N·m/kg for one 20 ms step, at a chance of 0.0012 to 0.12 per step| none in effect: the same impulse and rate per second as their 20 N/kg and 2 N·m/kg for 1/60 s  
No randomised physics| friction, mass and gains fixed| friction, mass and gains fixed| none  
**Learner**| | |   
Exploration| action noise of 1.0 to 1.4 of the range| action noise of 0.1 of the range| 10 to 14 times less noise  
The critic's role| baseline on visited states| same value, its slope weighted by 0.2 in the objective| we follow the critic's slope; PPO uses its values  
Step size| learning rate follows the policy change| fixed step, at its floor after update 4,000| fixed step; round 3 tested a rate that follows the policy change  
Gradient clipping| global norm 1| per-sample clip at 3 times the batch median, which removes most of the norm| clip per sample in place of one on the total  
Population and data| 6 blocks of 4,096 environments, 6.4 billion steps in 10 h| one policy, 1,024 environments| one policy, no population  
  
## Stage 2: precise assembly

Finetuning the play policy on assembly tasks. Not rated for realism.

Point| Play2Perfect| Ours| Differences  
---|---|---|---  
**Tasks and scene**| | |   
Tasks| tight insertion (L-peg, 0.5 mm per side), beam assembly steps 1 and 2 (Fabrica's beam at 3x scale), screwing a table leg (FurnitureBench), a USB-C plug (0.5 mm per side), a YCB fork (1 mm per side)| tight insertion, beam assembly steps 1 and 2, screwing, the USB-C plug| no fork  
Collision shapes of part and fixture| SDF meshes for the inserted feature and the hole, convex hulls and boxes for the rest; the plug and its socket are boxes| boxes, cylinders and convex hulls of at most 48 vertices: the SDF meshes cut into hulls (CoACD), a piece that is nearly a box made that box; the L-peg, its socket, the plug and its socket exact boxes| hulls in place of SDF meshes in the beams. Their joints touch exactly when seated in the CAD; ours have 0.25 mm per side, so the part can go in under soft contacts (without it a dropped beam caught on the rim)  
Screw thread| modelled (SDF meshes of leg and hole), pitch 9.4 mm| modelled: a square thread of 16 boxes per turn along the helix on the leg's 10 mm core and in a 16-sided bore, their radii from upstream's meshes (crest 12.19 mm, hole crest 10.4 mm), pitch 9.37 mm, firmer contacts on its pieces; turned, the leg sinks 9.6 mm per turn, and 20 N pressed down moves it no more than its 0.5 mm play| square flanks instead of sloped ones (sloped hulls let a push slide through); 0.5 mm of play along the axis  
Fixture| kinematic, fixed where it was placed| a body on two horizontal slides with damping 1e6 N·s/m and armature 10 kg| it can move: at most 4 µm in 1 s of random actions  
Fixture place| hole x within ±0.1875 m and y within ±0.1 m of the table centre, no yaw| the same, in our frame (turned by 90° about the vertical)| none  
Part at the start| dropped from 25 cm above the table, x and y within ±0.1 m| resting flat at any yaw, x and y within ±0.1 m, at least 1 cm clear of the fixture| no drop: the part starts on one resting side  
Hand at the start| Play2Perfect's arm pose, palm 17.7 cm above the table| palm 22 cm above the table (35 cm for beam step 2, whose fixture is 20.5 cm tall)| 4.3 cm higher: at the play start height the thumb began inside the socket in 10% of starts  
**Goals, reward and success**| | |   
Goal chain| a pre-insert pose above the seated one (5 cm; 3.75 cm for the beams, 2.5 cm for screwing), then the seated pose; screwing has a lead-in and 8 quarter turns down the thread, 10 goals; the goals follow the fixture| the same goals from upstream's problem definitions| none  
Goal test| keypoints within 1 cm x 1.5 for 10 steps (5 mm for screwing), no curriculum| keypoints within 1 cm x 1.5 for 10 steps (5 mm for screwing), no curriculum| none  
Goal seen by the policy| off by up to ±2 mm in x and y, drawn per episode| off by up to ±2 mm in x and y, drawn per episode| none  
Retract phase| after the last goal: done once the part stays within 7.5 mm of it with the fingertips 10 cm from it on average; reward 1 per metre of fingertip distance per step while it stays, bonus 5,000| the same test; 0.3 per metre per step and a bonus of 1,500| reward scaled by 0.3, as our near payment of 30 is their 100  
Reward| the play reward with the lift terms off: keypoint progress, fingertip approach, goal bonuses, joint-speed penalty| our play reward with lift off: reach, goal and near levels at every step, joint-speed penalty, finger effort cost 4; no far slope or bonus| levels at every step in place of progress records and bonuses; the finger effort cost  
Success measure| all goals reached in the first episode of each world (the retract reported apart); starts that end within a few steps left out| all goals reached (inserted) and retracted, first episode of each world, 256 or 512 starts| no starts left out: ours all start clear  
**Observations and realism**| | |   
Policy inputs| the play inputs (object scale, keypoints, goal), LSTM| the play inputs and the last 4 actions, one-frame MLP| no LSTM  
Asymmetric actor-critic| the critic gets clean values: the actor's inputs plus palm and object velocity, timers and trackers; the actor's are noisy and late| the critic gets the actor's inputs, clean (the true, current part pose)| Open, not ported: our critic lacks upstream's 8 privileged signals: the palm's velocity; the object's velocity, linear and angular; the largest keypoint distance to the goal; the closest fingertip distance; the lifted flag; episode progress; successes so far; the last reward (the learner feeds actor and critic the same input). Both give the critic the actor's own input as well, the usual guard against the known bias of a critic that knows what the actor cannot  
Realism settings| as in play: delays of 0 to 2 steps, the part's pose up to 9 steps stale with 1 cm and 5° noise, pushes| as in play: delays of 0 to 2 steps, the part's pose up to 9 steps stale with 1 cm and 5° noise, pushes on the lifted part (16.7 N/kg, 1.67 N·m/kg)| up to 40 ms of delay against 33 ms, as in play  
**Learner and results**| | |   
Starting point| the play policy's weights: actor with its LSTM and action noise, observation normaliser, critic; a fresh optimiser| the play run's last full checkpoint: actor, its moving average, critic and critic normaliser; fresh optimiser and counters| no LSTM  
Training run| PPO with a population (SAPG), 12,288 environments, 1 day on one RTX A6000| gradients through the simulator, 2,048 environments, 1 h on one GH200| 24 times shorter, 6 times fewer environments, another learner  
Step size| learning rate 1e-4 with the KL-adaptive schedule (KL 0.016), as in play| 0.3 x the play run's rates (actor 6e-5, regression 1.8e-4, target step 0.009), cosine to 0.1 x by update 4,000| a fixed schedule at lower rates: the play rates swung between 74 and 99% over the last 30 min of a 1 h finetune, these held 97 to 100%  
Curriculum| none| none (a clearance curriculum from 8 to 0.5 mm was tried and gained nothing)| none  
Gradient through contacts| not used (PPO)| exact through the part's contacts with the fixture (float64 check against finite differences, median error 6e-8); a hand servo at its force limit takes the engine's surrogate by default (the exact mode trained the same)| PPO needs no gradient  
Results, tight insertion| after a day: 95% at 4 mm, 92% at 1 mm, 80% at 0.2 mm (success = all goals)| after 1 h, four runs at update 10,000: inserted 73 to 98% at 0.2 mm, 78 to 99% at 0.5 mm, 83 to 98% at 1 mm, 78 to 98% at 4 mm; with the 0.3 x step sizes 97 to 100% at 0.5 mm over the last 30 min| an hour instead of a day; at 4 mm our parts often lean after the release, so the retract counts less often  
Results, the other four tasks| solved within about 2 to 5 h each (curves only, no numbers in the text)| scenes built 19 December; 1 h runs from the noisy play policies on Clariden: seed 0 (job 4230291, screwing there with a first thread that a push could slide through), then the box thread and seed 1 (job 4230542)| not yet trained  
  
## Why this audit

Our policies for Play2Perfect's tool task grab a tool, carry it for about a second and then stop. The fingers hold one posture and the arm creeps. I traced the stop to one difference between our port and the original: Play2Perfect commands the fingers with absolute positions, and our port used increments that get stuck at the end of a joint's range.

That raised the question of what else differs. Five agents compared our port with the released Play2Perfect code line by line. Three more checked each Play2Perfect setting against the real robot: the KUKA iiwa 14 arm, the Sharpa hand, and what the paper and its predecessor ran on hardware. This page lists every difference they found, 41 points in all.

Matching Play2Perfect is not the same as matching reality. Some of its settings describe the robot, some only roughly, and some are values the robot cannot have. Each point rates both Play2Perfect's setting and ours.

## Result of the first test round

I switched the fixes on in eight training runs of 2 h each on Clariden, on the 1,200 tools with goals 0 to 180° away. With everything on, 76 to 77% of evaluation episodes succeed after 2 h, against 15% for the old setup. The old setup's two 10 h runs ended at 31% and 15%.

  * Absolute finger targets remove the lock. Finger targets sit at a range end in 4% of steps after 1.5 s, against 91%. Alone this does not raise success.
  * The slow arm with Play2Perfect's arm servo is the largest step: 76% against 29% for the same run without them. The two were only tested together.
  * The continuous quaternion sign, the lower critic weight and the joint-speed penalty each raise success on top of absolute fingers, to 44%, 49% and 29%.
  * With the arm settings in place, adding the quaternion sign and the critic weight makes training faster in the first hour and changes nothing at 2 h.



Every setup except the full one has a single seed. Tables are in the test section.

## The default setup now

Since 16 December the default has a damping ratio of 0.8 on arm joints 1 to 4 and a weight of 0.2 on the critic's slope. In round 2 a run with each change scored about half a goal more per episode, with one seed each. Rounds 5 to 7 train with both, and with Play2Perfect's damping on joints 5 to 7.

Since 17 December each arm joint has its own speed limit, from 0.21 to 0.70 rad/s, and the servo gets 80% velocity feed-forward. In [the damping study](https://claude.ai/artifact/DpbWgtXk6KHvZVKS2H9Jxt) (Lyra) this reached 14.2 goals per episode against 5.0 for the old limit of 0.15 rad/s, and it kept 11.1 when commands arrived 40 ms late. A goal now also counts only if the tool is within 15° of it. In round 8 this default reaches about 20 goals per episode after 4 h, and training it with lower friction makes it more robust. So since the same day friction is 1.0 at the fingertips and 0.5 everywhere else, instead of 1.0 everywhere. Since the evening of 17 December the round handles also collide as capsules, as in Play2Perfect, instead of flat-ended cylinders. Every run in rounds 2 to 7 on this page has the old limit and no angle limit, so later scores do not compare with them. The new default has not been trained as a whole yet.

The rest is the winning setup of round 1, the default since 15 December: absolute finger targets, Play2Perfect's arm stiffness, joint-speed penalty and continuous quaternions, with an actor that sees one frame and has no LSTM. The goals are Play2Perfect's too. The first goal lies anywhere in its volume, and each next one within 10 cm per axis and 90° of the last, with 10 s for each and up to 50 in a row. Since 16 December I leave out goals that the arm cannot reach or that put the tool into the table. [The bench page](https://claude.ai/artifact/8MUNy8piJzNv4cUHpt2ZMa) shows examples. So rounds 5 to 7 have slightly easier goals than rounds 2 to 4, and their scores do not compare directly.

Three more settings changed the same day to match reality. The arm has the real torque limit of each joint instead of 300 N·m everywhere. The endless plane is now Play2Perfect's 0.475 × 0.4 m table, so tools can fall off. The arm's base stands where Play2Perfect's does, 0.53 m below the table top and 0.80 m from its centre. Round 5 compares the old scene with the new one. The score is the same, and the fingers do slightly more of the tool's turning in the new scene.

Three of our current settings are still not realistic: the arm's missing rotor inertia and joint friction, the missing delay, and the exact view of the tool. The last two matter most for a real robot. With Play2Perfect's delays and noise switched on, a policy that never trained with them drops from about 7 goals in 20 s to 2. Training with them brings it back to about 5 (round 7).

The new goals needed two changes to our reward, because earlier runs with them reached almost none. Reaching a goal now pays about 300, and far goals pull with a constant slope. The measure changes as well: rounds 2 to 8 count goals reached per episode. Their numbers cannot be compared with the success rates of round 1.

## Round 2: four changes on the new goals

Finished on 16 December (Clariden, job 4200871). Scores are means over the last 10 minutes of training, 8 or 9 evaluations of 256 episodes each. Updates/s is the mean of the whole run. Each run trains for 2 h with one seed. In rounds 2 to 4 "the default" is the one of 15 December, with Play2Perfect's arm damping and torque limits, critic weight 0.1 and the endless plane.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
damp08| the default, with the damping of every arm joint set to a ratio of 0.8 at the start pose. That raises it on the first four joints (the first two from 0.25) and lowers it on the three wrist joints (the last one from 6.2)| 4.8| 75%| 100%| 1.25  
mass2| the default, with every tool at twice its weight and inertia| 3.6| 69%| 98%| 1.31  
absarm_vg02| round 1's absarm with critic weight 0.2| 4.7| 77%| 99%| 1.24  
absarm_delta| round 1's absarm with the old incremental finger commands| 1.3| 41%| 99%| 1.25  
  
The two runs of the plain default end at 4.1 and 4.3 goals per episode. Damping 0.8 (4.8) and absarm with critic weight 0.2 (4.7) end about 0.5 higher, which is more than the gap between the two default seeds, but each is a single run. Doubled weights cost about half a goal (3.6). Incremental fingers are far behind at 1.3, but that run also keeps critic weight 1, so I cannot split the gap between the fingers and the critic.

Round 1's absarm has the old quaternion sign and critic weight 1. The reference runs of the plain default are in round 4.

## Round 3: step size, memory and critic size

Finished on 16 December (Clariden, job 4200952). Each run trains for 2 h with one seed, from the same default.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
adapt| the learning rate of the policy follows the measured policy change, with no schedule| 2.7| 45%| 66%| 1.33  
lstm| the actor gets an LSTM of 1,024 units in front of its MLP, and sees the tool's velocity. The critic sees the velocity too| 1.9| 52%| 97%| 1.21  
lstm_crit2| the same, with a critic twice as wide| 1.8| 52%| 99%| 1.17  
lstm_adapt| the LSTM and velocity, with the learning rate of adapt| 3.9| 71%| 96%| 1.26  
  
The LSTM with the normal schedule learns much more slowly than the default: 1.9 goals per episode against 4.1 and 4.3. Doubling the critic does not help. With the adaptive rate the LSTM reaches 3.9, so most of its gap came from the step size falling too early. It still does not beat the default.

Without the LSTM, the adaptive rate keeps up with the default for about 90 minutes and then loses ground. Between updates 7,000 and 8,100 the share of lifted tools fell from over 90% to about 40% and goals per episode from 3.9 to 1.5, on all six tools. Its last evaluation was back at 3.9 goals with 79% lifted. The controller cut the rate once, to two thirds, and then left it there, so the policy kept changing by about 0.013 per update for the whole run. A step that never shrinks is the likely reason for the drop, but I have not tested that.

Inputs stay exact and undelayed in all four. Round 7 adds noise and delay.

## Round 4: the plain default, and the changes combined

Finished on 16 December (Clariden, job 4201211). Each run trains for 2 h.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
default, seed 0| the default with no change, as the reference for rounds 2 and 3| 4.1| 71%| 99%| 1.29  
default, seed 1| the same with another seed| 4.3| 72%| 99%| 1.26  
combo| damping ratio 0.8, tools at twice their weight, and the adaptive learning rate| 5.0| 77%| 99%| 1.26  
combo_lstm| the same, with the LSTM and the tool's velocity| 3.0| 61%| 93%| 1.24  
  
Combo has the highest score of the twelve runs, 5.0 goals per episode, although its tools weigh twice as much. On the same heavy tools the default setup reaches 3.6 (mass2). Combo did not show the drop that the adaptive rate had on its own. Adding the LSTM lowers the score to 3.0. Both combined runs have one seed.

Runs with doubled weights are also evaluated on the doubled tools.

## Round 5: Play2Perfect's scene against ours

Finished on 16 December (job 4209339). The two setups differ only in the scene. Both have the real torque limits and the reachable goals. Rounds 5 to 7 run on the newer engine version M13, which makes about 2.6 times as many updates in the same time as rounds 2 to 4.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
before, seed 0| the default in our old scene: endless plane, arm base level with it, old start pose| 11.0| 92%| 100%| 3.50  
before, seed 1| the same with another seed| 10.7| 91%| 100%| 3.37  
after, seed 0| the default with Play2Perfect's table, arm base and start pose| 10.9| 90%| 99%| 3.29  
after, seed 1| the same with another seed| 11.0| 91%| 100%| 3.33  
  
I also recorded each policy on 256 starts and counted only the first 20 s, which is how I scored Play2Perfect's released policy in its own simulator. Counting stops 10 s after the last goal or when the tool falls. The last column is the share of the tool's turning between two goals that happens inside the hand.

First 20 s of 256 starts (Clariden)| Goals, seed 0 and 1| At least one goal| Stalled 10 s| Tool fell| Turning done by the fingers  
---|---|---|---|---|---  
before| 6.8 and 6.6| 87% and 87%| 33% and 37%| cannot happen| 78% and 78%  
after| 7.0 and 6.6| 86% and 88%| 27% and 29%| 26% and 24%| 82% and 82%  
Play2Perfect's policy, 7 days of training| 10.3 (one policy)| 82%| 8%| 25%| 82%, from 20 clips  
  
The new scene does not change the score. The fingers do a little more of the turning, the same share as in Play2Perfect's clips, and stalls get rarer. In exchange the tool can now fall off the table.

The runs of rounds 5 and 6 and the two runs without memory in round 7 trained for 1.83 to 1.95 h instead of 2 h, because the time limit in my job script was too tight. The 20 s recordings use their last saved policies, from 1.81 to 1.91 h.

## Round 6: a simpler reward, and finger speed commands

Finished on 16 December (job 4209463). The reference is "after" in round 5.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
simple, seed 0| the reward pays only when the fingertips get closer to the tool, the tool rises or it gets closer to the goal, plus 30 per step at the goal and the speed penalty| 5.5| 72%| 99%| 3.38  
simple, seed 1| the same with another seed| 5.2| 66%| 99%| 3.38  
fspeed, seed 0| the fingers are commanded by speed instead of position| 9.0| 90%| 100%| 3.05  
fspeed, seed 1| the same with another seed| 8.3| 87%| 100%| 3.23  
  
Neither helps. The simpler reward reaches about half the goals of the default, and finger speed commands about a fifth fewer.

## Round 7: Play2Perfect's delays and noisy tool pose

Finished on 16 December (job 4210044). Actions and observations are 0 to 2 steps late. The policy sees a tool pose that is up to 9 steps old, with 1 cm and 5° of noise. The scores in this table are with the delays and noise on.

Run (Clariden)| Setup| Goals per episode| At least one goal| Tool lifted| Updates/s  
---|---|---|---|---|---  
late, seed 0| the default, trained with delays and noise| 7.7| 86%| 99%| 3.10  
late, seed 1| the same with another seed| 7.5| 84%| 99%| 3.12  
late_lstm, seed 0| the same, with an LSTM of 1,024 units in front of the MLP| 2.9| 70%| 100%| 2.75  
late_lstm, seed 1| the same with another seed| 3.1| 70%| 99%| 2.70  
  
Recorded on 256 starts each, first 20 s, goals per episode for seed 0 and seed 1:

Policy (Clariden)| Delays and noise on| Delays and noise off  
---|---|---  
the default, trained without them ("after" in round 5)| 1.9 and 1.9| 7.0 and 6.6  
trained with them| 5.6 and 4.5| 4.8 and 4.2  
trained with them, with the LSTM| 2.4 and 2.8| 1.8 and 2.3  
  
Training with the delays and noise makes the policy two to three times better when they are present. It costs about a third of the score when they are not. The LSTM does not help here. It learns more slowly, as in round 3, and I have not tried it for longer or with the adaptive rate on these inputs.

## Round 8: 4 h with the new default, two rewards and lower friction

Finished on 17 December on Lyra (jobs 297290 to 297297), one RTX PRO 6000 per run. The reference is the default of 17 December, which had not been trained as a whole before. The other three setups each change one thing. A goal counts only within 15° here, and the arm is faster, so these scores do not compare with rounds 2 to 7. The table shows the mean of the last ten evaluations, about the last 30 minutes.

Setup (Lyra)| What changes| Goals per episode, seed 0 and 1| At least one goal| Updates/s  
---|---|---|---|---  
default| nothing| 19.7 and 20.5| 96% and 97%| 2.5 and 2.5  
friction| 1.0 at the fingertips and 0.5 everywhere else, in place of 1.0 everywhere| 22.8 and 24.0| 96% and 96%| 2.6 and 2.6  
near curve| the payment near a goal follows the mean keypoint distance: 0, 4, 10, 23 and 40 at 5, 3, 2, 1 and 0.5 cm. The steps that count towards a goal pay it in full, and every step pays ten times its change| 12.4 and 11.6| 93% and 92%| 2.6 and 2.6  
Play2Perfect's reward| their reward in our learner, all of it times 0.3. Our policy sees the records it depends on, which only their critic sees| 2.1 and 0.6| 52% and 29%| 2.7 and 2.8  
  
Play2Perfect averages the friction of two touching surfaces and our simulator takes the larger one. Its 1.5 at the fingertips and 0.5 elsewhere therefore become 1.0 and 0.5 in ours.

Each setup above is scored with its own friction. To separate an easier scene from a better policy, I recorded the final policies of both with either friction, on the same 256 starts, and counted the first 20 s:

First 20 s of 256 starts (Lyra)| Goals with friction 1.0 everywhere| Goals with 1.0 tips, 0.5 rest| Tool fell, 1.0 everywhere| Tool fell, 1.0 tips, 0.5 rest  
---|---|---|---|---  
default| 16.9 and 16.8| 13.3 and 13.5| 18% and 12%| 35% and 33%  
trained with lower friction| 16.4 and 18.6| 17.1 and 17.5| 18% and 12%| 23% and 25%  
  
Training with lower friction costs nothing when friction is high and gives about 30% more goals when it is low. It is the default since 17 December.

The recordings also show where the two rewards lose their goals:

First 20 s of 256 starts (Lyra)| Goals| Tool fell| Stalled 10 s| Median time per goal after the first| Farthest keypoint when a goal is paid  
---|---|---|---|---|---  
default| 16.9 and 16.8| 18% and 12%| 18% and 23%| 0.52 and 0.51 s| 1.2 and 1.1 cm  
near curve| 11.0 and 10.3| 65% and 60%| 15% and 19%| 0.48 and 0.52 s| 0.6 and 0.6 cm  
Play2Perfect's reward| 1.5 and 0.9| 20% and 18%| 62% and 71%| 2.0 and 2.2 s| 2.5 and 2.5 cm  
  
With the curve the policy gets twice as close to each goal, as intended, and is as fast from one goal to the next. It drops the tool four times as often, which ends the episode: 6 drops per 100 goals against 1. The drops happen in the middle of a move, with the tool still 14 to 19 cm and 70 to 92° from its goal, and the default's drops look the same but are rarer. With Play2Perfect's reward the policy lifts the tool and then takes four times as long per goal, and it slips out of the goal zone before the goal is paid in 69% and 81% of cases.

The likely cause is the size of the payment. A goal pays up to 800 with the curve, half of it for the approach, against 300 in the default. Averaged over the steps with the tool in the air, the near terms pay 16 to 17 per step against 6, and all other terms together about 4 in both. In training the curve's policies already lost the tool three times as often from 4,500 updates on. A curve scaled down to 300 per goal would test this. I have not run it.

**31** points where our default differs from Play2Perfect

**10** points where it is the same

**15** points about our code or training, not the robot

## How to read the colours

The colours say only whether a setting is realistic for the KUKA arm, the Sharpa hand and the way they are used. The row has the colour of Play2Perfect's setting and the Ours column the colour of ours. That Play2Perfect's policy ran on a robot does not make a single setting realistic, so I no longer count it.

Realistic| The hardware has this value or could run with it, or it describes how the robot is used. 17 points for Play2Perfect, 17 for us.  
---|---  
Partly realistic| Simplified, or true for only part of the robot. 7 points for Play2Perfect, 8 for us.  
Not realistic| The real robot does not behave this way. 2 points for Play2Perfect, 1 for us.  
Not a realism question| It concerns our code or how the policy is trained. 15 points.  
  
None of this was measured on a robot by me. The real-robot verdicts come from the paper, the released robot code of the predecessor project, manufacturer figures and published measurements. Where a verdict rests on inference, the point says so.

## Commands and actuation

Everything between the policy's output and the torque on a joint.

### Finger commands

Play2Perfect reads each of the 22 finger actions as a position inside the joint's range. The servo target then follows it with weight 0.1 per 60 Hz step, a time constant of 0.16 s. Our port moved the target by up to 0.1 rad per 20 ms step and stopped it at the range end.

With increments, a command that pushes against the range end does nothing, so its gradient is exactly zero. In the four 10 h policies 56 to 95% of finger commands sit in that state after 1.5 s, and the median finger joint moves 0.06 to 0.24° in the last second. This is the lock seen in the replays.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** I read the upstream action code. Check job 4196799 (Clariden): after a command of 0.9 held for 60 steps, 100% of finger commands have zero slope with increments and 0% with absolute targets.

**Against the real robot:** The predecessor project's robot nodes apply the same filter at 60 Hz and hand the result to the vendor's position mode at 100 Hz. The paper says the filter was added for hardware. Two caveats. Nobody ablated absolute against incremental targets. The real hand also runs with a speed coefficient of 0.3 and a current coefficient of 0.6 whose meaning is undocumented, so it may be slower and weaker than the simulated hand.

**Status:** `task.finger_action = "absolute"`, filter 0.12 per 50 Hz step. In the 2 h runs it removed the lock: finger targets sit at a range end in 4% of steps after 1.5 s, against 91% before. Alone it did not raise success (13% against 15%).

### Arm speed

Play2Perfect's arm target moves 1.5 rad/s × 1/60 s × 0.1 = 0.0025 rad per step at full command, which is 0.15 rad/s. Its moving average on the arm acts as a 0.1 gain on the increment. Ours moves 0.02 rad per 20 ms step, which is 1.0 rad/s.

This bears on the slow drift at the end of our episodes. The policies end with a small constant arm command of 0.03 to 0.28, and the same command moves our arm 6.7 times faster than theirs.

**Realism:** Play2Perfect: Realistic; ours: Partly realistic

**How it was checked:** I read the upstream action code and config. The check job confirms 0.003 rad per step with the option. I measured joint speeds and accelerations on the recordings.

**Against the real robot:** The real joints are rated at 1.3 to 2.4 rad/s, so 0.15 rad/s is 6 to 12% of what the arm can do. It is a deliberately slow setting, well inside what the hardware allows. Our old speed is 42 to 76% of the rated speeds, and a jump from rest to full command asks for about 50 rad/s², against acceleration limits of 9 to 16 rad/s² in the public model of this arm. In the recordings the policies stay inside the speed limits: the fastest joint reaches 32 to 73% of its rated speed. Accelerations stay below 9 rad/s² in 99% of steps and peak at 9 to 36 rad/s², so the peaks are beyond what the arm can follow. The slow cap is what makes the unmeasured arm properties below harmless. One cost for us: our episodes last 4 s against their 10 s per goal, so a slow arm leaves less time for the turn.

**Status:** `task.arm_d` since 17 December, one limit per joint, computed from the joint moves between goals in the old scene. In [the damping study](https://claude.ai/artifact/DpbWgtXk6KHvZVKS2H9Jxt) (Lyra) these limits with feed-forward reached 14.2 goals per episode against 5.0 for 0.15 rad/s, and 11.1 with commands 40 ms late. One limit of 1.0 rad/s, the default for a few hours before, reached 17.3 but only 0.4 with late commands. In round 1 the slow arm was tested only together with the arm servo: 76% success at 2 h, against 29% without the two. The limits are 14 to 31% of the rated joint speeds. I have not checked the accelerations they ask for, so I rate ours as partly realistic.

### Arm servo gains

Play2Perfect drives the seven arm joints with stiffness 600, 600, 500, 400, 200, 200, 200 N·m/rad and damping 27.0, 27.0, 24.7, 22.1, 9.75, 9.15, 9.15 N·m·s/rad. Ours used the public MuJoCo model's servo, 2,000 and 200 on every joint. That is 3 to 10 times stiffer and 7 to 22 times more damped.

The bench page lists the robot as "P2P's URDF, converted". That is true for the hand and wrong for the arm.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** I read the gains in the upstream robot file. The check job prints them from the built model. Check job 4200870 (Clariden) also measured the arm's inertia at the start pose. Joint by joint, Play2Perfect's damping ratios are 0.25, 0.24, 0.58, 0.49, 1.34, 1.05 and 6.2 from base to wrist. Our old servo had 1.0, 1.0, 2.4, 2.0, 8.7, 7.2 and 43.

**Against the real robot:** These are most likely the joint impedance settings of the authors' own arm. A comment in the first author's earlier project labels the same list as taken from the robot's driver, with a damping ratio of 0.3. The driver is private, so this is inferred. It means the gains are right only for an arm that runs KUKA's joint impedance mode with these seven values. In plain position mode the real arm is far stiffer, and our old servo resembles that mode more. The damping values come from a formula that assumed a rotor inertia the simulation then leaves out, so the simulated wrist cannot ring where the real one might. KUKA's impedance mode accepts a damping ratio between 0 and 1 for each joint, according to the [message format of a public iiwa driver](https://github.com/IFL-CAMP/iiwa_stack/blob/master/iiwa_msgs/msg/JointImpedanceControlMode.msg). Our 0.8 on joints 1 to 4 is inside that range. The ratios of 1.34, 1.05 and 6.2 on joints 5 to 7 are outside it if only the links' inertia counts. They equal about 0.8 if these joints also carry 0.16 to 0.19 kg·m² of rotor inertia, which is my calculation and not a measurement of this arm.

**Status:** `task.arm_servo = "p2p"`. Tested only together with the slow arm: 76% success at 2 h, against 29% for the same run without the two arm settings. Since 16 December the default adds `task.arm_damping_ratio = 0.8` on joints 1 to 4 (`task.arm_damping_joints = 4`). Round 2 tested 0.8 on all seven joints: 4.8 goals per episode against 4.1 and 4.3, one seed. That made joint 7 rattle above 8 Hz, so joints 5 to 7 keep Play2Perfect's damping. Rounds 5 to 7 train with this. Since 17 December the servo also gets 80% velocity feed-forward (`task.arm_ff = 0.8`): its damping acts on the joint's speed minus 80% of the target's, so the arm trails a moving target less.

### Arm torque limit

Play2Perfect's robot file allows 300 N·m on all seven joints. Ours had no limit at all.

I measured what our policies do with that freedom. The arm servo's torque is above the real joint's limit in 0.1% of steps or fewer, in 2 to 6% of episodes. The peaks are 394 N·m on the second joint, whose real limit is 320, and 130 N·m on the sixth, whose real limit is 40. The target leads the joint by less than 5° in 99% of steps and by more than 10° in one of the 1,024 episodes. So the missing limit shows in rare peaks and not in typical motion.

**Realism:** Play2Perfect: Not realistic; ours: Realistic

**How it was checked:** I read the limit in the upstream URDF and measured torque and target error on the recordings.

**Against the real robot:** The real arm is rated at 320, 320, 176, 176, 110, 40 and 40 N·m. So 300 is a placeholder that is 7.5 times too high on the wrist. Ours was worse: with no limit and a stiff servo, a blocked wrist joint passes 40 N·m within one control step. On the real robot the torque is bounded by something else. The robot node halts when a target is more than 10° from the joint, which caps the torque at 105 down to 35 N·m with their gains. Play2Perfect's simulation has no such halt, so a policy can learn to lean on a blocked joint in a way the robot refuses. Our policies would trip the halt in at most 1 of 256 episodes.

**Status:** `task.arm_torque = "real"` since 16 December, the rated limit of each joint. Before that the default had Play2Perfect's 300 N·m. The 10° halt is not implemented. With the slow arm and Play2Perfect's gains no recorded step is above a real joint limit and the largest target lead is 6°, so I expect little effect on training. All runs of rounds 5 to 7 have it.

### Arm rotor inertia, joint friction, speed limit

Neither side models the arm's rotor inertia or joint friction. Play2Perfect's file has a joint speed limit of 10 rad/s, which never acts. Ours has none.

**Realism:** Play2Perfect: Not realistic; ours: Not realistic

**How it was checked:** Read on both sides by the audit agents.

**Against the real robot:** About 1 kg·m² of rotor inertia has been measured on a base joint of this arm, and joint friction of 0.03 to 0.5 N·m. Leaving them out is a simplification that the slow arm target hides. With the faster limits we have since 17 December it may not stay hidden.

**Status:** Not changed.

### Finger servo gains, damping and torque limits

All 22 finger servos match: stiffness, damping, rotor inertia and torque limit, joint by joint.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Compared value by value by two agents.

**Against the real robot:** They are the hand vendor's model values, copied. The vendor says they are calibrated, and the authors did not identify them again. Play2Perfect's port sets finger joint friction to zero where its predecessor used 0.004 to 0.13 N·m. Its joint limits also exceed the firmware's by about 0.09 rad.

**Status:** As Play2Perfect's.

### Finger torque limit and the gradient

The engine clamps a servo's torque at its limit. A command that leads its joint by more than 0.21 rad at the fingertip joint, 0.25 to 0.47 rad at the base joints or 0.71 rad at the middle joint then has zero gradient. Absolute targets do not remove this.

I measured it on the 256-episode recordings of the four 10 h policies. After 1.5 s, 2 to 7% of finger servo steps are at the torque limit, with a median of 0 to 1 joints per hand. Next to 57 to 95% of commands that are pinned or saturated for either reason, this is minor.

**How it was checked:** Agent read the engine code. I measured the share on recordings (Clariden job 4196674).

**Against the real robot:** The limits themselves are the vendor's, and a real servo saturates too. The zero gradient is specific to our method. Absolute targets may reach the limit more often, so I will measure this again on the new runs.

**Status:** The engine's soft backward pass at the limit is untested.

### Start pose noise on the fingers

Our ±0.05 rad start noise is wider than the range of the four side-to-side finger joints, which is ±0.035 rad. Those joints and their targets start on the limit in about 30% of episodes. Play2Perfect scales the noise to 10% of each joint's range, so no joint starts on a limit.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read both sides. My check job shows 28% of finger targets at a range end at reset.

**Against the real robot:** Scaling to the range is the sensible choice. Play2Perfect also gives the joints start velocities of ±0.5 rad/s, which is reset noise. The real robot starts at rest.

**Status:** Not changed.

### Arm target at the joint range

Both sides clip the arm target at the joint range. Under our method a clipped arm target has zero gradient, as the fingers had.

I measured how often that happens. An arm target sits at a range end in 0, 1, 5 and 13% of episodes for the four policies, and in 0 to 1.9% of steps after 1.5 s. The arm is not part of the lock.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** Agent read both sides. I measured the share on the recordings.

**Against the real robot:** The real robot node clips arm targets 10° inside the joint range. Play2Perfect's simulation uses the full range. Our policies enter that last 10° in 1 to 21% of episodes.

**Status:** As Play2Perfect's.

### Control rate

Play2Perfect controls at 60 Hz with two physics steps of 1/120 s. We control at 50 Hz with three steps of 6.67 ms. The options above rescale per-step constants: the finger filter becomes 0.12 and the arm step 0.003 rad.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Listed on the bench page already.

**Against the real robot:** The real control loop runs at 60 Hz and the object tracker at 30 Hz.

**Status:** Not changed.

## Reward, goals and success

What the task pays for, when an episode counts as solved, and where the goals are.

### Motion penalty

Play2Perfect's two "action penalties" do not read the action. They penalise the absolute joint speed, 0.03 per rad/s on each arm joint and 0.003 on each finger joint. Ours penalised the squared action with weight 0.05, which is close to nothing for a small command.

An arm creeping at 0.1 rad/s for one second costs 0.18 in their reward and 0.00009 in ours. Nothing in our reward discouraged the slow drift.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** I read the upstream reward function and its weights.

**Against the real robot:** The paper gives the purpose as reducing hardware wear. No ablation exists.

**Status:** `task.w_vel_arm = 0.03`, `task.w_vel_hand = 0.003`, with the corner at zero speed rounded so the slope is defined at rest. On top of absolute fingers it raised success at 2 h from 13% to 29%, one seed each. Half of that run's failures end with still fingers.

### Reward shape

Play2Perfect pays for progress. Before the lift it pays 50 per metre for each fingertip that gets closer to the tool than ever before. After the lift it pays 200 per metre for the keypoint distance beating its own record. It adds 300 once for lifting, and 100 per step near the goal for 10 steps, which is 1,000 per goal.

Ours pays levels at every step: reach, lift, a tanh term on the goal distance with a 10 cm scale, and a Gaussian bonus with a 2 cm scale.

I do not copy their reward. Its bonuses have zero gradient, and its record-keeping terms depend on trackers that only their critic sees. A smooth level reward is the right kind for our method. What ours lacks is slope far from the goal. At the median start distance of 17 cm the goal term has 12% of its near-goal slope. For a pure rotation error of 135 to 180° it keeps 18%.

**How it was checked:** Agent reconstructed both rewards term by term from the code. The slopes are its arithmetic.

**Against the real robot:** Their reward is exploration shaping for PPO, inherited from a predecessor that was never run on hardware.

**Status:** With the chained goals I added a constant slope of 2 per metre of keypoint distance, up to 60 cm (`task.w_far`). On 19 December I removed it and the 2 cm bonus (`task.w_far = 0`, `task.w_bonus = 0`): 1 h on Clariden, noisy config, seed 0, training eval 21.7 against 17.9 and 17.1 with both, 33.8 goals over 120 s against 21.9 and 24.1, and half the falls. Removing the bonus alone scored 16.0; removing reach and lift too dropped it to 3.9. The reward is now reach, lift, goal, near and the costs.

### Keypoints

Play2Perfect measures the goal error with four keypoints of one fixed size, ±10.6, 2.3 and 2.0 cm, whatever the tool. It uses the largest of the four distances. Our runs used keypoints scaled to each tool, with the mean distance in the reward and the largest in the success test.

I suspected the scaled keypoints of hiding rotation about the handle's long axis. They carry 0.5 to 1.3 times the roll signal of the fixed ones, so they are not the cause of the stall.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent's arithmetic from both codes.

**Against the real robot:** The real goal node uses the same fixed-size keypoint distance.

**Status:** `task.obj_kp_reward = "fixed"`. The reward still uses the mean of the four distances, and reaching a goal uses the largest, as theirs.

### Success test

Play2Perfect counts a goal as reached when the largest keypoint distance stays within 1.5 times a tolerance for 10 steps in total. The tolerance starts at 2 cm and a curriculum shrinks it to 1 cm as the policy improves. In their 10 h run it never left 2 cm. Ours asks for 2 cm for 10 steps in a row, which is stricter.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read both sides and the 10 h run's log.

**Against the real robot:** The keypoint test and the 1 cm final tolerance matter on hardware. A simulation ablation in the paper shows that a 10 cm play tolerance fails to transfer. The curriculum and the step count are conveniences.

**Status:** Comes with `task.goals = "p2p"`. The evaluation keeps the tolerance at 2 cm. Since 17 December a goal also needs the tool within 15° of it (`task.p2p_rot_tol`), because the keypoints alone allow 59° of roll about the handle. Rounds 1 to 7 ran without that limit.

### Goals

Play2Perfect draws the first goal anywhere in a 0.7 × 0.4 × 0.35 m volume at any orientation. That goal is a mean 126° of rotation away, and 48% are beyond 135°. Each later goal is within 10 cm per axis and 90° of the last, up to 50 goals, with 10 s per goal.

Ours has one goal per episode, within 5 cm sideways and 12 to 18 cm up, turned 0 to 180°. The mean is 90° and 25% are beyond 135°. So our task asks for less rotation, and far goals are where our policies do worst.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read the samplers and computed the rotation distributions.

**Against the real robot:** Chained nearby goals match how the robot is used. The 50-goal cap and the timer are conveniences.

**Status:** `task.goals = "p2p"` is the default since 15 December. A check job confirmed the step between goals, the volume and which goal each step is paid for. Rounds 2 to 4 use it as it is. Since 16 December we leave out goals that cannot be reached (`task.goal_reach = 0.99`, `task.goal_clear = true`). With Play2Perfect's arm base, 6 to 10% of its goals lie beyond the arm's reach, and 4 to 6% put the tool more than 1 cm into the table. A goal now lies at most 0.99 m from the shoulder, 90% of the reach with a straight arm, and the turned tool stays above the table. In a check of 4,096 episodes with 20 further goals each, every sampled goal did. Play2Perfect has an option that lifts goals off the table. It is off for this robot and on for its Flexiv arm.

### Chained-goal mode pays nothing for a goal

This concerns only our runs with `task.goals = "p2p"`, not the bench page. We switch to the next goal before computing the reward, so the step that completes a goal is paid for its distance to the next one. The reward level falls from about 3.6 to a median 1.3 per step and nothing pays for the completion.

A policy that hovers just outside the tolerance collects 2.7 to 3.65 per step for the whole episode. That is worth 268 to 365, against about 266 for completing every goal. Not completing is at least as good.

**How it was checked:** Two agents found it independently in the code. The values are derived, not measured.

**Against the real robot:** Not a realism question. It is a bug in our reward for that mode.

**Status:** Each step is now paid for the goal that was in force during it. Each of the 10 counted steps near a goal pays 30, so a goal is worth about 300 (`task.w_near`). The amount is my choice and untested.

### Terminations and the table edge

Play2Perfect ends an episode when the tool falls off its narrow table. Ours has an infinite plane, so nothing can fall, and ends an episode when the held tool leaves a ±0.4 m box or rises above 0.7 m. Both sides bootstrap the value at a time-out and not at a termination.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read both sides.

**Against the real robot:** A finite table is real. The paper also describes ending an episode at 100 N of table force, which is absent from the released play code.

**Status:** `task.table = "p2p"` since 16 December: a box of Play2Perfect's size, and the episode ends when the tool is 0.43 m below its top, as there. In MuJoCo, 36 of 36 tools whose centre of mass started past the edge fell off, and 48 tools placed on the table stayed as still as on the plane, with slightly more wobble for cylinder handles. We also still end an episode when the tool leaves a box of ±0.4 m towards the arm and ±0.6 m sideways. In round 5 about a quarter of the episodes end with the tool off this table, as many as for Play2Perfect's own policy.

### Grip effort

Neither reward charges for finger effort or contact force; the only finger cost is 0.003 per rad/s of joint speed. Our 10 h default presses on the tool with a median 40 N while touching it, 50 N with the noisy config, against 26 N for Play2Perfect's 7-day policy. The tools weigh 0.04 to 5 N.

A touching finger's servo target sits about 11 mm inside the tool, so the squeeze is each servo's stiffness times that depth. It is not wasted: every change that lowered it on its own raised tool drops per goal by 15 to 65%, because the policy carries fast and the squeeze is its margin against slips.

**How it was checked:** Measured on Clariden: contact force, its force balance and the servo target depth on the 10 h policies, and 32 one-hour training tests of the causes (soft and stiff contacts, friction, noise, effort and force costs, caps).

**Against the real robot:** No measurement of the real hand's grip force on this task exists.

**Status:** `task.w_grip = 4` in the default since 19 December: a cost on the mean of (servo stiffness × target error / force limit)² over the finger servos. 1 h on Clariden, seed 0, with the reward before 19 December: weight 5 halved the median grip to 19 N at 14.7 goals per 20 s, against 14.8 and 16.3 for the default on seeds 0 and 1, with 0.039 drops per goal against 0.031 and 0.025. Weight 1 kept 33 N and weight 20 cost goals (11.7). On the current default (1 h, 1,024 worlds, seed 0): weight 4 gives 26 N and 10.2 goals against 59 N and 12.4 goals without it; ramped in from 3 to 12 goals per episode (`task.grip_ramp = "3,12"`, in the default since 19 December) it gives 25 and 26 N with 11.0 and 11.3 goals on seeds 0 and 1.

## Observations and critic

What the policy and the value network are given.

### Quaternion sign

We rebuilt the tool's and the palm's orientation with the rule w ≥ 0, so all four numbers change sign when the rotation passes 180°. Play2Perfect passes the simulator's quaternion through. An agent computed that the tool's quaternion flips between start and goal in 3, 10, 19 and 35% of episodes for goals 0 to 45, 45 to 90, 90 to 135 and 135 to 180° away.

I tested it on the recordings. 32 to 41% of episodes cross the flip. For goals up to 90° away, episodes that cross succeed less in all four policies, for example 24% against 57% on tools seed 0. For 135 to 180° goals there is no consistent difference. Crossing goes together with a lot of tool rotation, so this is a correlation. The 2 h run with the continuous sign is the test: 44% success against 13% without it, one seed each.

**How it was checked:** I read the sign rule in our code and measured crossings on recordings (Clariden job 4196674).

**Against the real robot:** Not a realism question. A tracker on the robot can output either convention.

**Status:** `task.quat_sign = "continuous"`. On top of absolute fingers: 44% success at 2 h against 13%, one seed each.

### Asymmetric actor-critic

Play2Perfect's critic sees 18 terms. Beyond the actor's 10 it gets palm and object velocity, the time since the last goal, the success count, the best-distance trackers and the lifted flag. Ours got only the actor's input, so its value at the end of a window cannot depend on how fast the tool is moving.

**How it was checked:** Agent read both sides.

**Against the real robot:** A critic with extra inputs is a training device. It is never run on the robot.

**Status:** I wrote `task.critic_extra = "objvel"`. Check job 4197271 showed it crashes the learner, which copies the critic's input statistics into the actor. It needs a change in the shared learner.

### Memory and object velocity for the actor

The actor's 10 terms contain no object velocity on either side. Play2Perfect's actor has an LSTM and can recover it from memory. Ours sees one frame.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read both configs.

**Against the real robot:** Memory matters on hardware in related work: in OpenAI's hand experiments the policy with memory reached a median 13 goals in a row against 3 to 3.5 without. The released hand node publishes no joint velocities, so where the real joint velocity comes from is unknown.

**Status:** No LSTM in the default. Round 3 put an LSTM of 1,024 units in front of the MLP, with the tool's exact velocity, and round 7 with late, noisy inputs. It scored below the default in both. With the noisy config the actor also sees its last 4 actions (`task.act_hist = 4`), which related work found better than memory under short delays. Over two seeds it gained about 1 goal in the first 20 s, within the spread between seeds.

### Observation precision

The actor's regression reads observations stored at 16-bit in raw units. Arm angles above 1 rad are then resolved in 7.8 mrad steps, against 20 mrad per full action. The effect is probably small.

**How it was checked:** Agent read the learner code.

**Against the real robot:** Not a realism question.

**Status:** Not changed.

## Physics and contact

Friction, contact stiffness, shapes and the scene.

### Friction

PhysX averages the two materials of a contact, so Play2Perfect's pairs are 1.0 for a fingertip on a tool and 0.5 for everything else. MuJoCo takes the larger value, so ours is 1.0 for every pair.

The bench page reads as if our fingertips grip less. In effect the fingertip grip is equal. The difference is elsewhere: in ours the palm and the middle finger segments hold a tool as well as the fingertips do, and a tool slides on the table at twice the force. That fits the low fingertip contact count in our policies, 1 to 1.7 of 5.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** Agents read both sides. The averaging rule is confirmed in the PhysX and Isaac Lab source.

**Against the real robot:** Nobody measured the real pad's friction. Silicone pads range from 0.4 to 1.7 and grip less under load. The vendor's own simulation uses 0.8 for pads, 0.1 for metal links and 0.5 for objects. Play2Perfect's values are plausible and on the optimistic side, and it never randomises them, where most related work does. Our 1.0 for tool on table and for hard links is unrealistic.

**Status:** `task.mu_tip = 1.0`, `task.mu_rest = 0.5` since 17 December, after round 8.

### Contact hardness

The hand conversion leaves `impratio = 10` on, and the scene keeps it with the pyramidal friction cone. The engine divides contact weights by it, as MuJoCo does. Every contact is then 10 times harder than the listed settings say: an effective impedance of 0.989 to 0.995 for a tool on the table.

So our contacts are near the hardest the soft model allows at this step size. The earlier figure of tools sinking up to 1.9 cm into the table then needs a force hundreds of times the tool's weight. Only the over-strong arm servo can supply that.

**How it was checked:** Agent read the setting and the engine formula. The depths are arithmetic, not measurements.

**Against the real robot:** Rigid contact is the simulator's default in Play2Perfect, neither more nor less real. A real fingertip pad gives by fractions of a millimetre, and a tool on a table not at all. Centimetres of sinking are never physical. MuJoCo's documentation advises against a high impratio with a pyramidal cone.

**Status:** Candidate: impratio 1 and a contact softness chosen on purpose.

### Hand contact settings

The bench page says our contacts use MuJoCo's defaults. That holds for a tool on the table only. Every hand geometry carries a time constant of 5 ms, which the substep raises to 13.3 ms, the shortest it allows. Our contacts also start at zero distance with a finite stiffness. Play2Perfect creates contacts 2 mm before touching. For a simulator that is differentiated, a force that grows from zero over a small margin is the smoother choice.

**How it was checked:** Agent read both sides.

**Against the real robot:** The vendor's and the public hand models soften only the fingertip pad.

**Status:** Not changed.

### Handle shape

600 of the 1,200 tools have a cylinder handle. Play2Perfect simulates those as capsules, with rounded ends. Ours collides flat-ended cylinders, with the mass of a capsule. Flat ends go through the general convex routine, which gives rougher contacts and gradients.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** Agent read both sides.

**Against the real robot:** The code comment gives the reason as performance. Real tool handles are neither shape.

**Status:** `task.obj_capsule = true` since 17 December, as Play2Perfect imports them.

### Table and robot base

In Play2Perfect the arm's base sits 0.53 m below the table top and 0.80 m from its centre. In ours the base stands on the table plane, 0.90 m away. The arm then works in a different part of its joint space for the same hand pose, with other joint-limit margins.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read both sides.

**Against the real robot:** Their layout is the real cell's.

**Status:** `task.arm_x = -0.8`, `task.arm_z = -0.53` since 16 December. The arm also starts in Play2Perfect's configuration, with the elbow low beside the table (`task.arm_pose = "p2p"`). Our palm still starts 11 to 15 cm above the table, lower than theirs. In a rough reach test the arm got to 64% of random goal positions with the palm down, against 92% from the old base, so the goals may be harder now. Play2Perfect's arm has the same geometry. In round 5 the score is the same before and after.

### Gravity on the robot

Play2Perfect switches gravity off for all robot links. Ours compensates it on the arm and the palm, and the finger links feel gravity. The sag is 0.005 to 0.012 rad at the finger joints.

**Realism:** Play2Perfect: Partly realistic; ours: Realistic

**How it was checked:** Agent read both sides.

**Against the real robot:** The real arm compensates gravity itself, to about 2% of its torque. Real fingers do feel gravity and their servos hold against it. Ours is the more realistic of the two here.

**Status:** I would not copy this one.

### Collision shapes

We fit capsules and boxes to the hand's meshes, and mesh points stick out of them by up to 2.7 to 4.2 mm. Four knuckle links collide in Play2Perfect and not in ours. Their arm links collide with tools. Ours collide with the table only. Both sides switch the hand's self-collision off.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** Agent compared our shapes with the stored meshes. Play2Perfect's collision meshes were not in the copy.

**Against the real robot:** With self-collision off, Play2Perfect limits the fingers' side-to-side range to ±2° so they cannot pass through each other on the robot.

**Status:** Not changed.

### Solver

Our own one-step checks against MuJoCo need 50 solver iterations to agree. Training runs with 10. A gradient taken at a solve that has not converged is inexact.

**How it was checked:** Agent read both sides and our engine notes.

**Against the real robot:** Not a realism question.

**Status:** Not changed.

### Objects

The pool matches: shapes, sizes, masses and inertias.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Checked by the physics agent and by our earlier engine validation.

**Against the real robot:** The real tool set weighs 13 to 333 g, inside the simulated range.

**Status:** Round 2 has one run with every tool at twice its weight.

## Starts and randomisation

Where episodes begin and what is disturbed during them.

### Start states

Play2Perfect drops the tool from about 10 cm at a random orientation, within ±10 cm. The hand starts open with the palm a median 28 cm above the table, and the arm joints vary by ±0.2 to 0.3 rad. Ours puts the tool at rest, turned only about the vertical, within ±6 cm. The fingers start pre-bent 13 cm above it and the arm varies by ±0.05 rad.

Our start is much easier, and the bench page does not list this.

**Realism:** Play2Perfect: Realistic; ours: Partly realistic

**How it was checked:** Two agents read both sides.

**Against the real robot:** A wide range of resting orientations is real. The drop is a way to sample them, and the real robot starts with the tool at rest. Ours is narrower than reality because a tool can rest on more than one side.

**Status:** Candidate: start from poses that were dropped and settled beforehand.

### Action and observation delay

Each step, Play2Perfect applies an action drawn from the last three and shows the policy an observation drawn from the last three. Ours acts on the exact current state every 20 ms, which lets a policy rely on fast corrections of a marginal hold.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read the code and the run config.

**Against the real robot:** The paper says the delays and noise were set to match measured levels. This is the best-justified block of their setup. No latency measurement of the real system is published.

**Status:** `task.delay_act = 2`, `task.delay_obs = 2`, on by default since 19 December (before only in `configs/p2p_tools_noisy.toml`; off in `configs/p2p_tools_clean.toml`). Our steps are 20 ms and theirs 16.7 ms, so the same counts are 20% longer in time. On 18 December, 1 h on Clariden, seed 0, delays up to 60 ms cost a third of the goals (training eval 13.9 against 20.8); every goal took 35% longer and stalls doubled. Giving the actor its last 4 actions (`task.act_hist = 4`, now in the noisy config) helps a little at most: over two seeds, 10.7 and 10.1 goals in the first 20 s against 8.8 and 10.2, stalls 2.2% of attempts against 3.0%. In the training eval seed 1 even reverses (13.4 with the history against 14.3 without). On the default without noise it changes nothing (16.7 and 16.4 against 16.7 and 17.1). It stays in the noisy config since it costs no speed. The delays themselves as inputs (`task.obs_lag`) added nothing on top.

### Stale and noisy object state

Play2Perfect shows the policy an object pose drawn from the last 10 steps, up to 150 ms old, with 1 cm of position noise and up to 5° of rotation noise.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read the code.

**Against the real robot:** The robot tracks the tool with one camera at 30 Hz and reuses the latest pose at 60 Hz. Tracking loss caused 44% of the failures in the predecessor's 120 real rollouts. Of everything our simulation leaves out, the exact and current object state is the most likely to break transfer. Published measurements of this tracker against motion capture put its error at 0.4 to 0.9 cm and 3 to 8° while the tool is in view, so 1 cm and 5° is the right size. With fingers hiding the tool the error grows to about 2 cm and 34°, and the tracker sometimes loses it. Play2Perfect's fresh noise at every step does not cover that, and we won't model occlusion either.

**Status:** `task.delay_obj = 9`, `task.noise_obj_pos = 0.01`, `task.noise_obj_rot = 5`, on by default since 19 December (off in `configs/p2p_tools_clean.toml`). Only the policy sees the late, noisy pose. The critic and the reward see the true one. On 18 December, 1 h on Clariden, seed 0, it cost about 8% of the goals (19.1 against 20.8).

### Pushes on a lifted tool

Play2Perfect kicks a lifted tool for one step with a force of about twice its weight, as often as six times a second in some environments. A hold that survives only without disturbance is selected against.

**Realism:** Play2Perfect: Realistic; ours: Realistic

**How it was checked:** Agent read the code. The paper says 20 N. The code applies 20 N per kg.

**Against the real robot:** Drops caused 35% of the predecessor's real failures, mostly with heavy tools.

**Status:** `task.push_force = 16.7`, `task.push_torque = 1.67` (N and N·m per kg for one 20 ms step: Play2Perfect's impulse at 60 Hz), a chance of 0.12 to 12% per step drawn per world, once the tool has been 15 cm up, as Play2Perfect's latch. On by default since 19 December (before only in the noisy config). Scaling the torque by mass rather than inertia spins a thin tool in free flight at about 70 rad/s after one push. On 18 December, 1 h on Clariden, seed 0, pushes cost about 8% of the goals (18.9 against 20.8).

### No randomised physics

Play2Perfect's released code randomises no physical parameter of the arm, the hand or the contacts. It relies on 1,200 varied objects. Matching it means training for one exact robot that nobody measured. Related work scales servo gains and friction by 0.5 to 2.

**Realism:** Play2Perfect: Partly realistic; ours: Partly realistic

**How it was checked:** Agents read the config.

**Against the real robot:** A gap in Play2Perfect itself.

**Status:** As Play2Perfect's.

## Learner

Play2Perfect trains with PPO and a population method (SAPG). We differentiate through the simulator. These points are about what PPO gets for free and our method does not.

### Exploration

PPO samples actions with a standard deviation as wide as the whole command range. A saturated mean still produces samples that are not saturated, and PPO needs no derivative through a clip. Our gradient is that derivative, so a flat region gives nothing.

With absolute finger targets and the filter, our noise of 0.1 moves a finger target by about 0.6% of its range per step. That may be too little now. The earlier result that more noise hurts was measured with increments.

**How it was checked:** Agent read both learners and their logs.

**Against the real robot:** Not a realism question.

**Status:** Candidate: one run with noise 0.3.

### The critic's role

Our objective is 32 steps of reward plus the critic's value at the window's end, and that value is 72% of it. PPO uses the critic's values on states the policy visits. We follow the critic's slope, which the same data does not pin down. On the cube the critic's part of the gradient was 10 times the reward's and nearly unrelated to the true one. Here its error of 12 to 15 exceeds what one millimetre closer is worth, about 4.

**How it was checked:** Agent derived the share from our config and logs. The cube numbers are from my earlier stall analysis.

**Against the real robot:** Not a realism question.

**Status:** `task.value_grad = 0.2` since 16 December, 0.1 before. With 0.2, round 2 reached 4.7 goals per episode against 4.1 and 4.3 for the default, but that run also had the old quaternion sign. The first test used 0.1, which won on household objects. On top of absolute fingers: 49% success at 2 h against 13%, one seed each. The tool is still held at the end in 85% of episodes against 93%.

### Step size

Each update moves our policy by a fixed, normalised amount whether or not the gradient carries signal. The schedule reaches its floor at update 4,000, so nine tenths of a 10 h run sits there. Play2Perfect raises or lowers its learning rate from the measured policy change, over a range of 50.

I measured our policy change on the round 1 logs. The actions move by 0.013 (RMS, of a range of ±1) per update at the start and by 0.0037 from update 4,000 on. Relative to our action noise of 0.1, the second number is what Play2Perfect's rule allows relative to its noise. So copying the rule literally would hold our step at its floor from the first update.

**How it was checked:** Agent read both learners and logs. I measured the change per update on three round 1 runs (Clariden).

**Against the real robot:** Not a realism question.

**Status:** Round 3 holds the change per update between 0.008 and 0.016, where our schedule starts, with Play2Perfect's factor of 1.5 up or down.

### Gradient clipping

Our clip cuts 27 to 35% of rows and removes 92 to 98% of the summed gradient norm, at every stage of training. It favours the bulk of typical episodes over the rare ones with large gradients.

**How it was checked:** Agent measured it from the 10 h log.

**Against the real robot:** Not a realism question.

**Status:** Not changed.

### Population and data

SAPG trains six copies of the policy with different exploration weights and shares their data. It is a guard against one policy settling in a poor habit. We train one policy.

**How it was checked:** Agent read the config and logs.

**Against the real robot:** Not a realism question.

**Status:** Not changed.

## Tests run for this audit

All jobs ran on Clariden (CSCS, GH200 nodes). The four policies are the final policies of the 10 h runs on the bench page: 1,200 tools with seeds 0 and 1, and the mix of 300 tools and 25 cuboids with seeds 0 and 1.

### The lock, on 256 episodes per policy

Job 4196674 recorded every evaluation start of each final policy. A finger command counts as pinned when it pushes on a target that is already at its range end.

Policy (Clariden)| Success| Finger commands pinned, 1.5 to 4 s| Arm joint creep, last second| Success, goal 0 to 45°| Success, goal 135 to 180°  
---|---|---|---|---|---  
Tools, seed 0| 31%| 79 to 85%| 3°| 48%| 12%  
Tools, seed 1| 15%| 95%| 13 to 14°| 35%| 0%  
Mix, seed 0| 54%| 56%| 2 to 3°| 84%| 37%  
Mix, seed 1| 33%| 86%| 2 to 3°| 75%| 13%  
  
Inside one policy, successes and failures are pinned alike. Failures make no progress after 1.5 s: their median rotation error is 84 to 91° at 1.5 s and 75 to 90° at the end. The policies succeed when the first grab and carry lands close enough, and cannot correct afterwards.

### Torque limit and quaternion flip, on the same recordings

Policy (Clariden)| Finger servo steps at the torque limit, after 1.5 s| Episodes that cross the quaternion flip| Success if crossed, goal 0 to 45°| Success if not crossed, goal 0 to 45°| Crossed, 45 to 90°| Not crossed, 45 to 90°  
---|---|---|---|---|---|---  
Tools, seed 0| 2.3%| 38%| 24%| 57%| 25%| 48%  
Tools, seed 1| 7.5%| 41%| 27%| 37%| 8%| 17%  
Mix, seed 0| 2.5%| 32%| 71%| 83%| 19%| 72%  
Mix, seed 1| 4.6%| 34%| 54%| 73%| 21%| 38%  
  
Each cell of the success columns holds 13 to 50 episodes, so single cells are noisy. The direction is the same in all eight pairs. For goals beyond 90° the pairs disagree, and mix seed 0 reverses for 135 to 180° (62% crossed against 17% not).

### The arm against the real robot's limits, on the same recordings

The servo torque is computed from the recorded target, joint angle and joint speed at the end of each 20 ms control step, with our old gains of 2,000 and 200. Peaks inside a step are not seen.

Policy (Clariden)| Episodes with torque above a real limit| Steps with torque above a real limit| Largest target lead| Fastest joint, share of rated speed| Episodes with an arm target at a range end| Episodes entering the last 10° of a range  
---|---|---|---|---|---|---  
Tools, seed 0| 5%| 0.1%| 11.0°| 73%| 1%| 5%  
Tools, seed 1| 6%| 0.1%| 8.2°| 69%| 13%| 21%  
Mix, seed 0| 2%| under 0.05%| 5.0°| 72%| 0%| 1%  
Mix, seed 1| 5%| 0.1%| 5.7°| 72%| 5%| 6%  
  
The real limits are 320, 320, 176, 176, 110, 40 and 40 N·m, and 1.3 to 2.4 rad/s. The real robot node halts at a target lead of 10°. Our fast arm with its stiff servo stays inside the real arm's speed and, apart from rare peaks, its torque. That weakens the realism case against our old arm settings. The case for the slow arm is that the hardware follows it with a wide margin, and that the speed penalty and the drift point to it.

### Check jobs for the new options

  * Job 4196799 (3.3 min). The absolute finger rule matches its closed form to 0.0001 rad. After a command of 0.9 held for 60 steps, no finger target is at a range end and no finger command has zero slope. With increments both shares are 100%.
  * Job 4197271 (3.5 min). The scene builds with Play2Perfect's arm servos, the speed penalty matches its formula and the continuous quaternions describe the same rotations. Training with the wider critic input crashed in its first update.
  * Job 4197380 (2.9 min). The same check without the critic input passed, and 2 minutes of training with all remaining options ran 233 updates. Two minutes says nothing about learning.



### Training runs, 2 h each

Jobs 4197333 and 4197334 ran eight trainings on two nodes, on the 1,200 tools with goals 0 to 180° away. The jobs were started with a 3 h budget and then cut to 2 h. The trainer saves its full state every 1,000 updates, so I ended each run at the saved state nearest 2 h of training and recorded that policy. The step schedules of the learner count updates and not hours, so a run ended this way equals a run planned for that length.

Run (Clariden)| What is switched on  
---|---  
base| nothing: the setup of the 10 h runs  
abs| absolute finger targets  
absvel| absolute fingers and the joint-speed penalty  
absquat| absolute fingers and the continuous quaternion sign  
absvg| absolute fingers and critic weight 0.1  
absarm| absolute fingers, the speed penalty, the slow arm and Play2Perfect's arm servo  
all, seeds 0 and 1| all of the above  
  
### Success during training

The trainer evaluates 256 episodes every 25 updates. Each cell is the mean of the 30 to 45 evaluations within 5 minutes of the mark. The last column is the mean over the final 10 minutes before the stop, where single evaluations scatter by 1 to 2 points.

Run (Clariden)| Updates| Training time| Success at 0.5 h| At 1 h| At 1.5 h| At the stop  
---|---|---|---|---|---|---  
base| 9,000| 1 h 54| 3%| 7%| 12%| 15%  
abs| 11,000| 2 h 02| 2%| 11%| 11%| 13%  
absvel| 10,000| 1 h 55| 1%| 12%| 19%| 29%  
absquat| 10,000| 2 h 00| 5%| 29%| 41%| 44%  
absvg| 12,000| 1 h 59| 23%| 40%| 47%| 49%  
absarm| 9,000| 1 h 55| 49%| 67%| 73%| 76%  
all, seed 0| 9,000| 1 h 55| 66%| 72%| 76%| 77%  
all, seed 1| 10,000| 2 h 05| 57%| 73%| 74%| 76%  
  
All runs except base use seed 0 unless marked. Runs differ in updates per hour because the options change the cost of a step, so the stops fall between 1 h 54 and 2 h 05.

### The lock in the recordings of the stopped policies

256 episodes per policy, recorded in the same jobs. A finger target at a range end is the state in which the old increments had zero gradient. It is counted over 1.5 to 4 s. Motion and creep are medians over the last second. The two failure columns are shares of the failed episodes.

Run (Clariden)| Success| Finger targets at a range end| Finger joint motion| Arm joint creep| Failures with still fingers| Failures with a still tool| Success, goal 0 to 45°| Success, goal 135 to 180°  
---|---|---|---|---|---|---|---|---  
base| 17%| 91%| 0.07°| 5.6°| 74%| 25%| 46%| 2%  
abs| 15%| 4%| 0.48°| 4.6°| 23%| 25%| 36%| 5%  
absvel| 30%| 8%| 0.19°| 3.2°| 50%| 34%| 44%| 10%  
absquat| 48%| 2%| 0.99°| 3.4°| 1%| 23%| 64%| 25%  
absvg| 50%| 3%| 0.74°| 7.4°| 17%| 20%| 66%| 28%  
absarm| 77%| 1.5%| 1.5°| 1.1°| 0%| 26%| 89%| 57%  
all, seed 0| 77%| 0.7%| 2.4°| 2.1°| 0%| 20%| 97%| 52%  
all, seed 1| 80%| 0.4%| 2.1°| 2.3°| 0%| 8%| 90%| 63%  
  
Fingers count as still when the median finger joint moves less than 0.2° in the last second, and the tool when its rotation error changes by less than 2°. The finger servo sits at its torque limit in 0.5 to 1.5% of steps after 1.5 s in the runs with absolute targets, against 2.5% in base.

  * The lock is gone in every run with absolute targets. The fingers keep moving to the end.
  * Removing the lock is not enough. The abs run succeeds as rarely as base, and its failures still make no progress.
  * The speed penalty without the slow arm brings still fingers back in half of the failures. My reading is that the policy has learned to stop moving, which the penalty rewards.
  * In the three runs with the arm settings no failure has still fingers. Their failures are far goals: the median failed goal starts 123 to 133° away, against 78 to 81° for successes, and the rotation error falls by 6 to 11° per second on average after the first half second, but by only 2 to 7° in the last second, and ends at 58 to 96°. So the fingers keep working, but they often do not turn the tool towards the goal. Of the 169 failures in these three runs, 51 end further from the goal than they started. In 17 the tool is no longer held at the end, and 24 of the others end within 30° of the goal. In 8 to 26% of the failures the tool does not turn at all in the last second.
  * Many failures are a roll error. In 63 of the 169 the hand still holds the tool and the handle points within 30° of its goal direction, but the tool is turned about the handle's long axis, so the total error is above 45°.



### The arm of the stopped policies against the real robot's limits

Same method as the table above for the 10 h policies, with each run's own servo gains.

Run (Clariden)| Episodes with torque above a real limit| Largest target lead| Episodes with a lead over 10°| Episodes above a rated joint speed| Episodes with an arm target at a range end| Episodes entering the last 10° of a range  
---|---|---|---|---|---|---  
base| 9%| 34.9°| 5%| 2%| 10%| 14%  
abs| 16%| 43.3°| 3%| 3%| 6%| 16%  
absvel| 4%| 17.9°| 0.4%| 0%| 1%| 3%  
absquat| 16%| 5.2°| 0%| 0%| 2%| 3%  
absvg| 0.4%| 8.8°| 0%| 0%| 9%| 14%  
absarm| 0%| 2.4°| 0%| 0%| 0%| 0%  
all, seed 0| 0%| 4.5°| 0%| 0%| 0%| 0%  
all, seed 1| 0%| 6.0°| 0%| 0%| 0%| 0%  
  
With the slow arm and Play2Perfect's gains the servo torque peaks at 63 N·m on the second joint and 15 N·m on the sixth, and the fastest joint stays near 30% of its rated speed or below after the first 0.1 s. The 2 h policies with the old arm are rougher than the 10 h ones above: base and abs exceed a rated joint speed in 2 to 3% of episodes and would trip the 10° halt in 3 to 5%. This restores part of the realism case for the arm settings that the 10 h recordings had weakened.

### What the runs do not show

  * Every setup except the full one has one seed. The two seeds of the old 10 h runs ended at 31% and 15%, so differences of a few points between single runs mean nothing. The gaps between 15%, 44 to 49% and 76% are larger than that spread.
  * The slow arm, the arm servo and the speed penalty were not separated inside the arm group.
  * The quaternion sign and the critic weight were tested on top of absolute fingers and inside the full setup, not on top of the arm settings one at a time. Full and absarm end equal at 2 h.
  * The full setup drops the tool in 4% of evaluation episodes at the stop, against 1% for absarm. The critic weight alone holds the tool at the end in 85% of episodes against 93% for abs. That points at the critic weight, on one seed.
  * Two hours is not convergence. The curves of the three best runs still rise by 1 to 3 points per half hour.



## Rows of the bench page that need correcting

  * Robot. The page says "P2P's URDF, converted". The hand is. The arm was the public MuJoCo model with its own servo.
  * Action penalties. Play2Perfect's are penalties on joint speed, not on actions.
  * Friction. The row reads as if our fingertips grip less. The pair values are equal for fingertips and twice Play2Perfect's for everything else.
  * Contacts. Our hand contacts are not MuJoCo's defaults, and `impratio = 10` makes every contact 10 times harder than listed.
  * Goals. Play2Perfect's first goal is anywhere in its volume at any orientation. The page mentions only the chain.
  * Starts. Play2Perfect's harder start states are not listed at all.



## What I could not verify

  * The authors' arm driver is private. The control mode, the real gains and the latency of the arm are inferred from a code comment and the paper's wording.
  * No latency or accuracy figure for the object tracker is published.
  * Public data on the Sharpa hand is thin. Actuator type, bandwidth, pad material and pad friction are not published.
  * Paper statements were read through automatic text extraction. I do not quote them, and the wording should be checked before anyone does.
  * The paper and the released code disagree in places: the push strength, the delay ranges, the start noise and how the goal bonus is paid. This page follows the code.
  * Most numbers on our contact behaviour are arithmetic from formulas, not measurements. That includes the effective contact stiffness and the force needed for the 1.9 cm sinking.
  * Play2Perfect's own 10 h run on Clariden lifts tools and reaches almost no goals. Its authors train for 7 days. So none of its training ingredients could be judged by their effect at our time budget.



## Sources

  * Play2Perfect: [arXiv 2606.26428](https://arxiv.org/abs/2606.26428), code github.com/kushal2000/play2perfect at commit f67ef45.
  * SimToolReal, the predecessor with the same robot and action code and the released robot nodes: [arXiv 2602.16863](https://arxiv.org/abs/2602.16863).
  * Our port: branch `abs-fingers` of the Play2Perfect reproduction repository, on top of the objects branch. The default is `bptt/configs/p2p_tools.toml`.
  * The eight agent reports, with file and line for every claim: `play2perfect-timing/timing/oscillation/audit/`.


