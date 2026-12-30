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

## Building the company

You build four heroes one at a time. For each, you choose a race, then a class, then a way to
generate ability scores, then a name.

- **Roll:** 4d6, drop the lowest die, six times. You may reroll the whole set twice.
- **Point buy:** 27 points, every score from 8 to 15. A score costs 8=0, 9=1, 10=2, 11=3,
  12=4, 13=5, 14=7 or 15=9.
- **Standard array:** 15, 14, 13, 12, 10 and 8.

Type six numbers in the order STR DEX CON INT WIS CHA, or `auto` to put the highest scores
where the class needs them. The game shows the final scores with racial bonuses (marked `*`)
before you name the hero. `powers <class>` describes a class at any point.

`quick` fills the remaining places with ready-made heroes: a fighter, cleric, rogue and wizard,
or the classes you name (`quick paladin bard ranger druid`). Each gets the race that suits the
class and the standard array, placed by `auto`.

### Races

| Race | Bonuses | Trait |
|---|---|---|
| human | +1 to every score | one extra power point |
| elf | DEX +2, INT +1 | can search for traps (+2); +1 Will |
| dwarf | CON +2, WIS +1 | +2 Fortitude; +1 HP per level |
| halfling | DEX +2, CHA +1 | a natural 1 on an attack is rolled again |
| half-orc | STR +2, CON +1 | once per rest, drops to 1 HP instead of falling; critical hits roll one more die |
| gnome | INT +2, CON +1 | +2 Will, +1 Reflex |
| half-elf | CHA +2, DEX +1, CON +1 | +1 to all saves |

### Classes

| Class | Hit die | Weapon | Armor | Good saves | Fights with |
|---|---|---|---|---|---|
| fighter | d10 | longsword 1d8 | heavy (AC 16) | Fort | STR |
| cleric | d8 | heavy mace 1d8 | mail (AC 15) | Fort, Will | STR |
| rogue | d6 | rapier 1d6 | leather (AC 14 + DEX) | Ref | DEX |
| wizard | d4 | quarterstaff 1d6 | robes (AC 12 + DEX) | Will | STR; spells use INT |
| barbarian | d12 | greataxe 1d12 | none (AC 10 + DEX + CON) | Fort | STR |
| paladin | d10 | longsword 1d8 | heavy (AC 16) | Fort, Will | STR |
| ranger | d10 | longbow 1d8 | leather (AC 13 + DEX) | Fort, Ref | DEX |
| monk | d8 | unarmed 1d6 | none (AC 10 + DEX + WIS) | all three | DEX |
| bard | d8 | rapier 1d6 | leather (AC 13 + DEX) | Ref, Will | DEX |
| druid | d8 | club 1d6 | hides (AC 13 + DEX) | Fort, Will | STR; spells use WIS |

Fighters, barbarians, paladins and rangers gain a full point of attack bonus per level, wizards
half a point, and the rest three quarters.

## Combat

Every hero and every foe rolls initiative (d20 + DEX; foes add 1, Sereth adds 4). On each
hero's turn the game asks for that hero's orders: `attack [n]`, a power by its command word,
`defend` (+4 AC until that hero's next turn), `drink [hero]` or `flee`. The prompt lists the
command words that hero knows. Type `auto` to let the AI take one turn, or `fight` to let it
play the rest of the battle.

- An attack hits when d20 + attack bonus meets or beats the target's AC. A natural 1 always
  misses. A natural 20 always hits and doubles the damage dice.
- Foes aim at the front line. Fighters, barbarians and paladins draw the most attacks and
  wizards the fewest. A fighter using *guard* draws most attacks onto themselves.
- A hero at 0 HP or below is down and cannot act. A hero at −10 HP or below is slain. Downed
  heroes come round with 1 HP after the fight. A slain hero needs a cleric's *revive* or
  Mother Ilse's vigil in the chapel (`raise <name>`, 50 gold per level). The game ends only
  when every hero is down or slain at once.
- Every surviving hero gets the full XP for each foe killed.
- **Saving throws.** Traps and Sereth's elemental lash call for a Reflex save; a success halves
  the damage. Acolytes and the three priests cast *dread*: a Will save, or the hero loses their
  next turn. Drowned thralls and stone-bound brutes follow a hit with a Fortitude save against
  1d6 or 1d8 more damage.

## Class progression

Each class gains a power or a passive at every level from 1 to 6. Levels 2 to 6 come at 60,
200, 450, 800 and 1250 XP. Powers draw on a pool of points that only rest refills, and a
level-up adds the new points without refilling the pool. Powers marked *free* cost nothing.
`powers` in the game lists your party's classes in full, with command words and costs.

| Class | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| fighter | surge: one extra attack | cleave | guard (free) | weapon mastery: +1 hit, +2 damage | extra attack | last stand |
| cleric | heal; bless | healer's grace: +3 healing | prayer: heal the party | turn undead | revive | smite: +3d8 |
| rogue | sneak attack; feint | trap sense | evasion | uncanny dodge: +2 AC | shadowstrike | deadly precision: +2d6 sneak |
| wizard | fire bolt (free); magic missile | arcane ward: +2 AC | fireball | empowered spells | haste | spell mastery: free missiles |
| barbarian | rage: +2 damage, blows lose a third, three rounds | reckless attack (free) | danger sense: +3 Reflex | brutal critical | extra attack | relentless rage |
| paladin | lay on hands; divine smite: +2d8 | divine grace: +2 saves | aura of protection: allies +1 AC | improved smite | extra attack | radiant aura |
| ranger | hunter's mark: +1d6 on the quarry | favored terrain: +2 initiative | volley: an arrow at every foe | keen aim: +1 hit and damage | extra attack | slayer's eye |
| monk | martial arts: a second strike; flurry of blows | patient defense | evasion | stunning strike; 1d8 strikes | extra attack | wholeness of body |
| bard | inspire courage; healing word | jack of all trades: +1 saves, find traps | cutting words: a foe −3 to attack | song of rest | dissonant whispers | virtuoso |
| druid | thorn whip (free); mend | barkskin: +2 AC | entangle | wild shape: bear form | call lightning | regrowth |

A rogue's sneak attack applies against a foe that hasn't acted yet in the fight, or one an ally
has already struck this round. Healing powers (heal, prayer, revive, lay on hands, healing
word, mend and wholeness of body) also work outside fights.

## Equipment and loot

Each hero has three slots: weapon, armor and trinket. A hero starts with plain class gear,
which the AC and weapon in the class table assume. There are 84 unique items in three tiers.
Every class has its own weapon and armor at each tier and its own trinket at tiers 2 and 3,
and four trinkets can be used by anyone. Some examples:

| Class | Tier 2 | Tier 3 |
|---|---|---|
| fighter | Flametongue (+1d6 fire) | Thronebreaker (1d12, crits on 19-20) |
| cleric | Mace of disruption (+2d6 vs undead) | Hearthstone reliquary (+5 healing) |
| rogue | Viper's tooth (+1d6 sneak attack) | Whisper (keen, +1d6 sneak attack) |
| wizard | Wand of the Ember (+1 missile bolt) | Staff of the Four Thrones |
| barbarian | Mire-troll hide (+6 HP) | Ruin of Thrones (keen) |
| paladin | Dawnbringer (+1d6 vs undead) | Oathkeeper (1d10, +2d6 vs undead) |
| ranger | Heron-feather longbow | Galestring (1d10, keen) |
| monk | Hands of the river (+1 power) | Fists of the four winds (keen) |
| bard | Lute of Thornwick (+2 power, +2 healing) | Harp of the Four |
| druid | Sickle of the moon (+3 spell damage) | Staff of the stormcaller (+5 spell damage) |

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
fane, where the cult is on alert, the odds are 1 in 2. A bard with *song of rest* adds 2 HP per
bard level to every hero's recovery. The chapel sells healing potions for 25 gold each.

## Difficulty

Two dials in `world.blood` scale every foe: `FOE_HP_PERCENT` (currently 200) and `FOE_EDGE`, a
flat bonus to attack and damage (currently 2). The win rates below come from an automated
player that builds a `quick` company and fights with the built-in AI. It runs `equip best`
after looting and never goes back to the village to shop.

| Party | Wins |
|---|---|
| fighter, cleric, rogue, wizard | 33 of 40 |
| fighter, cleric, two wizards | 17 of 20 |
| fighter, two rogues, cleric | 16 of 20 |
| two fighters, two clerics | 15 of 20 |
| two barbarians, cleric, druid | 15 of 20 |
| barbarian, paladin, ranger, monk | 13 of 20 |
| bard, druid, paladin, fighter | 12 of 20 |
| monk, rogue, bard, wizard | 11 of 20 |

These figures move by two or three wins between sets of seeds. A party with no armored front
line, such as the last one, is the hardest to bring through.

## Tests

```sh
blood test
```

71 tests cover:
- creation: rolling, rerolls, point buy and the standard array, racial bonuses and `quick`;
- combat: the initiative loop, downed and slain heroes, every class's powers and when they
  unlock, racial traits, foe saves and status effects;
- the world: traps, the locked marsh track and nave seal, the chapel, resting and victory;
- equipment: the catalog, drops, equipping, swapping and selling;
- seeded replays and the win rates above.
