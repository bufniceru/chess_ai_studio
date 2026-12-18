Elo, uncertainty and promotion
===============================

A self-play game between identical weights supplies no absolute reference.
A fixed opponent pool lets you compare checkpoints on an **internal scale**.
Its numerical values depend on the opponents, their limits, the opening
suite and the candidate's search effort. They have no official FIDE meaning.

.. index:: Elo, W/D/L, performance estimate, K factor

From results to a rating
------------------------

Let :math:`W,D,L` be wins, draws and losses from the candidate's perspective.
Every draw counts for half a point. The observed score fraction and Elo
expected score against an opponent rated :math:`B` are

.. math::

   p=\frac{W+D/2}{W+D+L},\qquad
   E(R,B)=\frac{1}{1+10^{(B-R)/400}} .

The sequential diagnostic starts at the game-weighted reference mean and
updates after each game by :math:`R'=R+K(S-E(R,B))`, with
:math:`S\in\{0,0.5,1\}`. Against an equally rated opponent a win adds
10 points at the default :math:`K=20`. Order matters. Changing K affects
this diagnostic only.

The chart uses the full-match **performance estimate**. Against one fixed
reference, solving :math:`E(R,B)=p` gives

.. math::

   R=B+400\log_{10}\!\left(\frac{p}{1-p}\right), \quad 0<p<1 .

For multiple references :math:`B_j` with :math:`n_j` games at each
strength, the app finds one rating by bisection. This accounts for
different opponents and unequal allocations.

.. math::

   \frac{\sum_j n_j E(R,B_j)}{\sum_j n_j}=p .

For example, equal numbers of games against settings 1,400 and 1,800
with a combined 50% score imply 1,600. The two expected scores at
1,600 add to one. The method still works if the candidate wins every
game at one level and loses every game at another.

.. index:: confidence interval, Hoeffding bound, opening pairs

Why the interval can be wide
-----------------------------

A paired opening is the unit of evidence. A win and a draw on the same
opening give one pair score of :math:`(1+0.5)/2=0.75`. For :math:`n`
independent pairs, the app uses a conservative 95% score interval based
on `Hoeffding's inequality <https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf>`_.

.. math::

   h=\sqrt{\frac{\ln(40)}{2n}},\qquad
   [p_-,p_+] = [\max(0,p-h),\,\min(1,p+h)] .

Each interior endpoint is converted to Elo with the same opponent model.
At 0% or 100% the inverse formula has no finite point estimate. An
endpoint at zero or one also remains open. The interface shows a bound
where possible. Blank values in an export are deliberate.

.. admonition:: Example with one reference setting

   Against 1,600, a record of 30 wins, 40 draws and 30 losses is 50 points
   in 100 games. With 50 pairs, the interval spans about 30.8% to 69.2%,
   or **1,459 to 1,741**. With 100 losses the same protocol yields only
   an upper bound of about **1,350**.

.. raw:: html

   <section id="elo-lab" class="experiment" aria-label="Single-reference rating example">
     <div class="lab-heading">Try a hypothetical match</div>
     <div class="lab-inputs">
       <label>Reference<input id="ref-rating" type="number" step="1" min="0" max="5000" value="1600"></label>
       <label>Wins<input id="wins" type="number" step="1" min="0" max="10000" value="30"></label>
       <label>Draws<input id="draws" type="number" step="1" min="0" max="10000" value="40"></label>
       <label>Losses<input id="losses" type="number" step="1" min="0" max="10000" value="30"></label>
     </div>
     <div class="lab-buttons">
       <button type="button" data-record="30,40,30">Even score</button>
       <button type="button" data-record="0,0,100">All losses</button>
       <button type="button" data-record="120,160,120">Four times the sample</button>
     </div>
     <div class="interval-track" aria-hidden="true"><i></i><b></b></div>
     <div class="interval-key" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>
     <p id="estimates" aria-live="polite">50 pairs · Score 50% · Estimate 1,600 · 95% interval 1,459 to 1,741</p>
   </section>

The calculator assumes one rated opponent, even game counts and complete
color pairs. It runs only in this page. The band describes sampling
uncertainty under the assumed protocol. It cannot correct miscalibrated
reference strengths or dependence across pairs. Four times as many pairs
halve the score margin. Repeatedly changing the protocol defeats a
like-for-like comparison.

.. _promotion-test:

.. index:: champion promotion

How a challenger becomes champion
----------------------------------

The promotion decision uses **direct head-to-head scores**, independent
of the Stockfish estimate. The scheduled job must have champion comparison
enabled and the candidate must differ from its incumbent.

#. Play 50 pairs. Promote if the lower score bound exceeds 0.5. This
   takes at least **69.5 points in 100 games**.
#. If the score is below 0.5, keep the incumbent. If it is at least 0.5
   but the test is inconclusive, play another 50 pairs.
#. Evaluate all 100 pairs together. Promotion now takes at least **127.5
   points in 200 games**. Otherwise retain the incumbent.

Each planned decision uses a one-sided error allowance of 2.5%. Summing
the two allowances gives at most 5% per contest under the stated assumptions.
That guarantee does not extend to an unlimited series of challenges.
A stale job cannot displace an incumbent that has already changed.

Optional Glicko-2
-----------------

With :guilabel:`Glicko-2` enabled and rated references available, the
match details also include a one-period rating, rating deviation and
volatility. The calculation starts at 1,500 with deviation 350, volatility
0.06 and system constant 0.5. Reference deviations are set to zero.
This separate diagnostic neither carries state across checkpoints nor
changes the chart or promotion rule.

The calculation rescales a rating and its deviation as
:math:`\mu=(R-1500)/173.7178` and :math:`\phi=RD/173.7178`.
With the reference deviations fixed at zero, each game contributes an
expected score :math:`e_i`, a measure of information :math:`e_i(1-e_i)`
and a surprise :math:`S_i-e_i`.

.. math::

   e_i=\frac{1}{1+\exp(\mu_i-\mu)},\qquad
   I=\sum_i e_i(1-e_i),\qquad G=\sum_i (S_i-e_i).

Once the volatility iteration gives :math:`\sigma'`, the updated
deviation and rating on the internal scale are

.. math::

   \phi'=\left(\frac{1}{\phi^2+(\sigma')^2}+I\right)^{-1/2},
   \qquad \mu'=\mu+(\phi')^2G .

The reported rating is :math:`1500+173.7178\mu'`. The deviation is
:math:`173.7178\phi'`. Games against closely matched opponents supply
more information because :math:`e_i(1-e_i)` is largest at 0.5. The
`Glicko-2 worked example <https://glicko.net/glicko/glicko2.pdf>`_
describes the volatility calculation.
