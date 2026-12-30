# The Fane of the Four Thrones

A party-based text adventure with d20 rules, written in [Blood](https://github.com/anomalyco/blood).

The Cult of the Sundered Crown was broken twelve winters ago. Now smoke rises again from its
fane in the hills above the Blackmire. You lead a company of four from the village of
Thornwick. You clear the brigands from the old toll-keep and find the letter that shows the
way through the marsh. In the fane, you take a sigil-stone from each of the four elemental
chapels. The four stones open the seal over the undercroft, where Sereth, Voice of the Four
Thrones, waits with her elemental shards.

## Running it

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd fane
blood run                  # dice seeded from the clock
blood run -- --seed 42     # replay a particular game
blood build -o fane-game   # a native binary
```

At the start, type four callings (`fighter cleric rogue wizard`, or `1 1 2 4`), or press
Enter for one of each. Then type four names, or press Enter for the defaults.

## Combat

Every hero and every foe rolls initiative (d20 + DEX; foes add 1, Sereth adds 4). On each
hero's turn the game asks for that hero's orders: `attack [n]`, a class power, `defend`
(+4 AC until that hero's next turn), `drink [hero]` or `flee`. Type `auto` to let the AI take
one turn, or `fight` to let it play the rest of the battle.

- An attack hits when d20 + attack bonus meets or beats the target's AC. A natural 1 always
  misses. A natural 20 always hits and doubles the damage dice.
- Foes aim at the front line. Fighters draw the most attacks, then clerics, then rogues, then
  wizards. A fighter using *guard* draws most attacks onto themselves.
- A hero at 0 HP or below is down and cannot act. A hero at −10 HP or below is slain. Downed
  heroes come round with 1 HP after the fight. A slain hero needs a cleric's *revive* or
  Mother Ilse's vigil in the chapel (`raise <name>`, 50 gold per level). The game ends only
  when every hero is down or slain at once.
- Every surviving hero gets the full XP for each foe killed.
- Traps and Sereth's elemental lash call for a Reflex save from every hero. A successful save
  halves the damage.

## Class progression

Each class gains a power or a passive at every level from 1 to 6. Levels 2 to 6 come at 60,
200, 450, 800 and 1250 XP. Powers draw on a pool of points that only rest refills. A level-up
adds the new points but does not refill the pool. Type `powers` in the game for this table.

| Level | Fighter | Cleric | Rogue | Wizard |
|---|---|---|---|---|
| 1 | surge: an extra attack | heal (works on a fallen ally); bless: party +1 to hit and damage | sneak attack (passive); feint: force a sneak attack | missile: 2+ bolts that never miss |
| 2 | cleave: drop a foe, swing at the next | healer's grace: +3 to healing | trap sense: find and disarm traps, +1 Reflex | arcane ward: +2 AC |
| 3 | guard: attack, gain +2 AC and draw attacks | prayer: heal the whole party | evasion: no damage on a successful Reflex save | fireball: 1d6 per level to every foe |
| 4 | weapon mastery: +1 to hit, +2 damage | turn: 3d6 + level to every undead foe | uncanny dodge: +2 AC | empowered spells: bigger missiles and fireballs |
| 5 | extra attack: every attack strikes twice | revive: return a fallen or slain ally | shadowstrike: +4 to hit, always critical | haste: every hero gets an extra attack |
| 6 | last stand: survive a killing blow once per rest | smite: +3d8 holy damage | deadly precision: +2d6 sneak attack | spell mastery: missile costs nothing |

A rogue's sneak attack applies against a foe that hasn't acted yet in the fight, or one an ally
has already struck this round.

## Resting and supplies

Resting in Thornwick restores everything. Camping in the wild restores half of each hero's hit
points and refills every power pool, but a cult patrol finds the camp 1 time in 3. Inside the
fane, where the cult is on alert, the odds are 1 in 2. The chapel sells healing potions for 25
gold each.

## Difficulty

Two dials in `world.blood` scale every foe: `FOE_HP_PERCENT` (currently 150) and `FOE_EDGE`, a
flat bonus to attack and damage (currently 1). With these settings, an automated player that
fights with the built-in AI and never goes back to the village to shop wins about:

| Party | Wins |
|---|---|
| one of each class | 27 of 40 |
| two fighters, two clerics | 15 of 20 |
| fighter, two rogues, cleric | 13 of 20 |
| fighter, cleric, two wizards | 9 of 20 |

## Tests

```sh
blood test
```

32 tests cover party creation, the initiative loop, downed and slain heroes, each class's
powers and when they unlock, traps, the locked marsh track and nave seal, the chapel, resting,
victory, seeded replays, and the win rates above.
