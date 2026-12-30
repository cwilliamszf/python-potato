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

## Equipment and loot

Each hero has three slots: weapon, armor and trinket. A hero starts with plain class gear: a
longsword, heavy mace, rapier or quarterstaff, and the armor their class's AC assumes. There
are 36 unique items in three tiers. Every class has its own weapon and armor at each tier and
its own trinket at tiers 2 and 3, and five trinkets can be used by anyone.

| Class | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Fighter | Brigand's bastard sword (1d10), Scale hauberk | Flametongue (+1d6 fire), Banded mail, Vanguard's badge | Thronebreaker (1d12, crits on 19-20), Plate of the Broken Crown, Warlord's torc |
| Cleric | Iron morningstar, Blessed chain shirt | Mace of disruption (+2d6 vs undead), Hearthward breastplate, Prayer beads (+3 healing) | Sunforged maul (fire and holy), Vestments of the Quiet Hearth, Hearthstone reliquary (+5 healing) |
| Rogue | Fine stiletto, Oiled leather jerkin | Viper's tooth (+1d6 sneak), Shadowweave leathers, Cutpurse gloves | Whisper (keen, +1d6 sneak), Cloak of the Blackmire, Vial of smoke-glass |
| Wizard | Rowan staff (+1 power), Silk robes of warding | Wand of the Ember (+1 bolt), Robe of the magus, Pearl of power (+2 power) | Staff of the Four Thrones, Mantle of stars, Tome of the Voice |
| Anyone | Ring of protection, Lucky copper | Amulet of health (+8 HP) | Boots of the gale |

Besides plain bonuses to hit, damage, AC, HP, saves and initiative, items can add fire damage,
holy damage against undead, keen edges, sneak-attack dice, missile bolts, spell damage, extra
healing, or more power points.

- **Drops.** An ordinary foe drops an item 12% of the time. Leaders always drop one: Corwin
  Halt, the temple guardian, the three priests, the stone-bound brutes and Sereth. Item tier
  follows the region: tier 1 at the toll-keep, tier 2 from the marsh to the nave, tier 3 in
  the chapels and below. Leaders may drop a tier higher. Drops favor classes in your party,
  and no item drops twice. The marsh and the nave each hide a strongbox with a tier-2 item.
- **Commands** (outside a fight): `pack` lists what everyone wears and what the pack holds.
  `equip <n> [hero]` wears pack item n; with no hero named, it goes to whoever it helps most.
  `equip best` hands out the whole pack. Whatever a hero wore before goes back in the pack.
  `sell <n>` sells an item for half its worth in Thornwick.

## Resting and supplies

Resting in Thornwick restores everything. Camping in the wild restores half of each hero's hit
points and refills every power pool, but a cult patrol finds the camp 1 time in 3. Inside the
fane, where the cult is on alert, the odds are 1 in 2. The chapel sells healing potions for 25
gold each.

## Difficulty

Two dials in `world.blood` scale every foe: `FOE_HP_PERCENT` (currently 175) and `FOE_EDGE`, a
flat bonus to attack and damage (currently 1). With these settings, an automated player that
fights with the built-in AI, runs `equip best` after looting and never goes back to the
village to shop wins about:

| Party | Wins |
|---|---|
| one of each class | 28 of 40 |
| two fighters, two clerics | 19 of 20 |
| fighter, two rogues, cleric | 17 of 20 |
| fighter, cleric, two wizards | 9 of 20 |

## Tests

```sh
blood test
```

46 tests cover party creation, the initiative loop, downed and slain heroes, each class's
powers and when they unlock, traps, the catalog, drops, equipping, swapping and selling
gear, item effects, the locked marsh track and nave seal, the chapel, resting, victory,
seeded replays, and the win rates above.
