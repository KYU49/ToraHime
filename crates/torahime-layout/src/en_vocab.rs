//! Compact frequency-ranked English vocabulary for seamless QWERTY Glide decoding.
//! Zero runtime disk assets required (~20 KB static word table).

const COMMON_ENGLISH_WORDS: &str = "\
the be to of and a in that have i it for not on with he as you do at this but his by from \
they we say her she or an will my one all would there their what so up out if about who \
get which go me when make can like time no just him know take people into year your good \
some could them see other than then now look only come its over think also back after use \
two how our work first well way even new want because any these give day most us answer \
question problem example message please thanks thank sorry hello world today tomorrow \
yesterday morning afternoon evening night week month meeting project email phone number \
address name place home office school room house city country japan tokyo osaka kyoto \
english japanese language keyboard swipe glide input typing text word words letter \
letters sentence story book read reading write writing send sent call calls talk talking \
ask asked tell told help helped need needed feel feeling find found leave left put keep \
begin began seem seemed turn turned start started show showed hear heard play played run \
move moved live lived believe hold bring happen must provide sit stand lose pay meet \
include continue set learn change lead understand watch follow stop create speak allow \
add spend grow open walk win offer remember love consider appear buy wait serve die \
expect build stay fall cut reach kill remain suggest raise pass sell require report \
decide pull return explain hope develop carry break receive agree support hit produce \
eat cover catch draw choose cause point listen realize accept check share join save \
close clear clean copy paste edit delete undo redo search zoom print upload download \
install update remove reset cancel apply confirm submit enter back next skip done ready \
wait loading error warning info notice status result output input data file files folder \
app apps menu page tab view list item card button switch slider icon bar panel screen \
window size width height color theme light dark font style sound audio video photo image \
camera music game map note notes task tasks plan plans goal goals idea ideas news blog \
post chat mail link web site url host port server client cloud local model token cache \
memory speed fast slow high low big small long short old young early late near far \
left right down top bottom center middle side front back inside outside above below \
before during until since while where wherever whenever however therefore although \
though because unless whether between among through across along around against toward \
without within behind beyond upon into onto over under again already always never \
often sometimes usually almost quite rather really very still even much many little \
few several every each both either neither another same different other such own \
certain sure possible impossible likely unlikely easy hard simple complex clear \
important special common normal general public private personal social political \
economic local global national human natural real true false yes no okay ok fine \
great nice cool awesome amazing happy glad sad angry afraid tired busy free safe \
danger strong weak heavy light hot cold warm wet dry bright loud quiet soft rough \
smooth sweet sour fresh clean dirty rich poor cheap expensive full empty open closed \
alive dead awake asleep sick well better best worse worst more less least able \
unable ready willing available correct wrong right exact approximate total average \
single double triple half quarter whole part piece group team class crowd family \
friend friends parent parents mother father sister brother child children baby boy \
girl man men woman women person people user users owner member leader teacher student \
doctor nurse driver worker player artist writer singer actor chef manager engineer \
developer designer scientist researcher lawyer judge police officer soldier farmer \
customer client guest visitor neighbor partner husband wife son daughter uncle aunt \
cousin body head face eye eyes ear ears nose mouth tooth teeth lip lips tongue neck \
throat shoulder arm arms hand hands finger fingers chest heart back stomach leg legs \
knee foot feet toe skin hair blood bone brain mind soul voice breath sleep dream \
smile laugh cry kiss hug touch hold shake nod wave point step jump climb swim fly \
ride drive travel trip tour visit arrive depart flight train bus car bike taxi \
subway station airport hotel ticket passport luggage bag box case bottle cup glass \
plate bowl spoon fork knife table chair desk bed sofa door wall floor roof window \
stairs yard garden park tree trees flower flowers leaf grass wood stone rock sand \
soil mud water river lake sea ocean wave rain snow wind storm cloud clouds sky sun \
moon star stars fire ice heat smoke air earth planet universe nature forest mountain \
hill valley desert island beach shore bridge road street lane path corner block town \
village region state province district border area zone field farm land space \
energy power force light shade shadow shape line circle square cross angle edge \
surface center level scale degree rate ratio count amount number figure sum value \
price cost fee tax bill rent wage salary income profit loss budget fund bank cash \
coin card credit debit loan debt trade market store shop mall sale deal order \
product brand quality service supply demand company firm business industry factory \
office desk paper pen pencil note book page letter card mail stamp box gift bag \
shirt pants coat dress shoes hat belt ring watch glass glasses key lock tool \
wheel rope wire pipe tube tank pump motor engine gear belt battery cable plug \
charger screen display keyboard mouse laptop desktop tablet phone mobile speaker \
headset mic camera lens sensor chip cpu gpu ram disk drive usb wifi bluetooth \
network router signal speed ping lag bug fix patch test bench log trace crash \
hang freeze boot crash build compile link deploy release branch commit merge push \
pull clone fork diff review issue ticket doc docs guide spec api sdk cli gui \
android windows linux macos ios chrome safari firefox edge git github google apple \
microsoft amazon twitter discord slack zoom youtube netflix spotify reddit wiki \
rust python kotlin java swift dart go cpp node react vue html css json yaml xml \
toml sql http https tcp udp dns tls ssh url uri uuid sha aes utf ascii unicode \
alpha beta gamma delta epsilon sigma omega lambda theta pi zero one two three \
four five six seven eight nine ten eleven twelve thirteen fourteen fifteen \
sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy \
eighty ninety hundred thousand million billion first second third fourth fifth \
sixth seventh eighth ninth tenth once twice sunday monday tuesday wednesday \
thursday friday saturday january february march april may june july august \
september october november december spring summer autumn fall winter north south \
east west coffee tea milk juice beer wine soda water bread rice pasta noodle \
soup salad meat beef pork chicken fish egg eggs cheese butter sugar salt pepper \
oil sauce cake pie cookie candy chocolate fruit apple banana orange lemon grape \
peach pear berry cherry melon tomato potato onion garlic carrot corn bean pea \
rice sushi ramen curry tofu miso bento breakfast lunch dinner snack meal menu \
dish cook bake boil fry roast grill slice chop mix pour stir taste smell dog \
cat bird fish horse cow pig sheep goat duck chicken rabbit bear wolf fox deer \
lion tiger panda whale shark dolphin frog snake turtle spider ant bee fly bug \
music song tune beat note voice band guitar piano drum violin flute jazz rock pop \
art paint draw sketch film movie show actor stage dance sport ball team match \
game race score goal win lose tie cup run walk bike swim ski surf golf tennis \
soccer baseball basketball football chess card dice luck chance risk fate \
rule rules law laws court crime peace war army gun bomb shield sword king queen \
prince princess god lord church temple shrine angel ghost magic dream truth lie \
fact myth tale joke fun joy mood hope fear hate care trust doubt pride shame \
guilt pain hurt wound cure heal health drug pill dose clinic hospital virus cell \
gene blood bone pulse stress rest break holiday vacation party wedding birthday \
gift wish cheer toast welcome goodbye bye please excuse pardon hello hey hi yo \
yeah yep nope nah sure indeed maybe perhaps probably possibly actually basically \
certainly clearly completely directly easily especially eventually exactly \
finally generally gradually greatly happily heavily honestly immediately indeed \
initially largely mainly merely mostly naturally nearly necessarily normally \
obviously originally particularly partly perfectly personally physically possibly \
practically precisely previously primarily probably properly quickly quietly \
rapidly rarely readily recently regularly relatively repeatedly roughly sadly \
safely seriously sharply shortly significantly similarly simply slightly slowly \
smoothly softly solely somewhat soon specially specifically strongly suddenly \
surely totally truly typically ultimately unfortunately usually widely \
abroad absent absolute abstract absurd academic accent accident account \
accurate accuse achieve acid acoustic acquire across act action active \
activity actor actual adapt add addition adjust admire admit adopt adult \
advance advantage adventure advertise advice advise aerial affair affect \
afford afraid agency agenda agent aggressive agree agreement ahead aid aim \
air aircraft airline alarm album alcohol alert algebra alien align alike \
alive allege allow alloy ally almost alone along alongside alter alternate \
alternative although altitude aluminum amateur amaze amazing ambition \
among amount amusing analog analysis analyze ancestor anchor ancient anger \
angry animal ankle announce annoy annual anonymous another answer antenna \
anticipate anxiety anxious anybody anyhow anyone anything anyway anywhere \
apart apartment apologize apology apparent appeal appear appetite applaud \
apple appliance applicable application apply appoint appointment appreciate \
approach appropriate approval approve april apron arch architect archive \
area arena argue argument arise arm armed armor army around arrange \
arrangement array arrest arrival arrive arrow art article artificial artist \
artistic ash aside asleep aspect assault assemble assert assess asset assign \
assignment assist assistance assistant associate association assume \
assumption assure astonish athlete athletic atmosphere atom atomic attach \
attack attain attempt attend attention attitude attract attraction \
attractive attribute auction audience audio audit august aunt author \
authority auto automatic automation autumn auxiliary available avenue \
average avoid awake award aware awareness away awesome awful awkward axis \
baby bachelor backbone background backup backward bacon bacteria badge \
badly bag baggage bake baker balance balcony bald ball ballet balloon ballot \
bamboo ban banana band bandage bank banker banking banner bar bare barely \
bargain bark barn barrel barrier base baseball basement basic basically \
basin basis basket basketball bat batch bath bathroom battery battle bay \
beach bead beam bean bear beard beast beat beautiful beauty became because \
become bed bedroom bee beef beer before beg begin beginning behave behavior \
behind being belief believe bell belly belong below belt bench bend \
beneath benefit berry beside besides best bet betray better between beyond \
bias bicycle bid big bike bill billion bin bind biology bird birth birthday \
biscuit bishop bit bite bitter bizarre black blade blame blank blanket \
blast blaze bleed blend bless blind blink bliss block blog blonde blood \
bloom blossom blot blouse blow blue bluff blunt blur blush board boast \
boat body boil bold bolt bomb bond bone bonus book boom boost boot booth \
border bore boring born borrow boss both bother bottle bottom bounce bound \
boundary bouquet bow bowl box boy boycott brace bracket brain brake branch \
brand brass brave bread break breakfast breast breath breathe breed breeze \
brew brick bride bridge brief bright brilliant bring brisk broad broadcast \
broccoli broke broken bronze brook broom brother brow brown browse browser \
bruise brush brutal bubble bucket buckle bud budget buffalo buffer buffet \
bug build builder building bulb bulk bull bullet bulletin bump bunch bundle \
bunker burden bureau burger burn burst bury bus bush business busy but \
butter butterfly button buy buyer buzz bypass cab cabin cabinet cable cache \
cactus cafe cage cake calculate calendar calf call calm camera camp campaign \
campus can canal cancel cancer candidate candle candy cane cannon canoe \
canon canvas canyon cap capable capacity cape capital captain caption \
capture car carbon card care career careful careless cargo carpet carriage \
carrot carry cart cartoon carve cascade case cash casino cast castle casual \
cat catalog catch category cattle caught cause caution cave cease ceiling \
celebrate cell cellar cement cemetery census cent center central century \
ceramic cereal ceremony certain certainly chain chair chairman chalk \
challenge chamber champion championship chance change channel chaos chap \
chapter character characteristic charge charity charm chart charter chase \
chat cheap cheat check cheek cheer cheese chef chemical chemistry cherry \
chest chew chick chicken chief child childhood chill chimney chin china \
chip chocolate choice choke choose chop chord chorus chose chosen chronic \
chunk church cigar cinema circle circuit circular circulate circumference \
circumstance cite citizen city civic civil civilian claim clamp clap \
clarify clarity clash clasp classic classical classroom clause claw clay \
clean clear clearly clerk clever click client cliff climate climb clinic \
clip cloak clock clone close closely closer closest closet cloth clothes \
clothing cloud cloudy clover club clue clump cluster clutch coach coal \
coarse coast coat cobra code coffee coil coin coincide cold collaborate \
collapse collar colleague collect collection collective collector college \
collide collision colonial colony color colorful column comb combat combine \
combined come comedy comfort comfortable comic command commander comment \
commerce commercial commission commit commitment committee common commonly \
communicate communication community compact companion company compare \
comparison compartment compass compel compensate compete competition \
competitive competitor compile complain complaint complement complete \
completely complex complexity compliance complicate complicated component \
compose composer composition compound comprehensive compress comprise \
compromise compute computer conceal concede conceive concentrate concept \
concern concerned concert conclude conclusion concrete condemn condition \
conduct cone confer conference confess confidence confident confirm \
conflict conform confront confuse confusion congratulate congress connect \
connection conquer conscience conscious consciousness consensus consent \
consequence conservative consider considerable consideration consist \
consistent console consolidate constant constantly constitute constitution \
construct construction consult consultant consume consumer consumption \
contact contain container contemporary contend content contest context \
continent continue continuous contract contradict contrary contrast \
contribute contribution control controversial controversy convenience \
convenient convention conventional conversation convert convey convince \
cook cookie cool cooperate cooperation coordinate cope copper copy coral \
cord core corn corner corporate corporation correct correction correlate \
correspond corridor corrupt corruption cosmic cost costume cottage cotton \
couch cough could council counsel count counter counterpart country \
county couple courage course court courtyard cousin cover coverage cow \
coward cozy crack cradle craft crane crash crate crater crave crawl \
crazy cream create creation creative creature credential credible credit \
creek creep crew cricket crime criminal cripple crisis crisp criterion \
critic critical criticism criticize crop cross crow crowd crown crucial \
crude cruel cruise crumb crush crust cry crystal cube cubic cue cuff \
cultivate cultural culture cup cupboard curb cure curiosity curious curl \
currency current currently curriculum curse curtain curve cushion custom \
customer cut cute cycle cylinder cynical dad daily dairy dam damage damp \
dance dancer danger dangerous dare dark darkness darling dash data \
database date daughter dawn day daylight dead deadline deadly deaf deal \
dealer dear death debate debt decade decay deceit deceive december decent \
decide decision deck declare decline decorate decoration decrease dedicate \
deed deep deeply deer defeat defect defend defender defense defensive \
defer define definite definitely definition degree delay delegate delete \
deliberate delicate delicious delight deliver delivery demand democracy \
democratic demon demonstrate denial dense density dental dentist deny \
depart department departure depend dependent depict deploy deposit depress \
depression depth deputy derive descend describe description desert deserve \
design designer desire desk desperate despite dessert destination destroy \
destruction detail detailed detect detective detector determine develop \
developer development device devil devise devote dialogue diamond diary \
dictate dictionary die diet differ difference different differently difficult \
difficulty dig digest digit digital dignity dilemma dim dimension diminish \
dine dinner dip diplomat direct direction directly director dirt dirty \
disable disabled disagree disappear disappoint disaster disc discard \
discipline disclose discount discourage discover discovery discrete discuss \
discussion disease disgust dish disk dislike dismiss disorder dispatch \
display dispose dispute disregard disrupt dissolve distance distant \
distinct distinction distinguish distort distract distribute distribution \
district disturb dive diverse diversity divide dividend divine division \
divorce dizzy dock doctor doctrine document documentary dog doll dollar \
dolphin domain dome domestic dominant dominate donate donation donkey donor \
doom door doorway dose dot double doubt dough dove down downward dozen \
draft drag dragon drain drama dramatic dramatically draw drawer drawing \
dread dream dress drift drill drink drip drive driver driveway drop drought \
drown drum drunk dry dual duck due dull dumb dump dune duplicate durable \
duration during dusk dust dusty duty dwarf dwell dying dynamic eager eagle \
ear early earn earnest earth earthquake ease easily east eastern easy eat \
echo eclipse ecology economic economics economist economy ecosystem edge \
edit edition editor educate education educational effect effective \
effectively efficiency efficient effort egg ego eight eighteen eighth eighty \
either elaborate elbow elder elect election electric electrical electricity \
electron electronic elegance elegant element elementary elephant elevate \
elevator eleven eligible eliminate elite else elsewhere email embarrass \
embassy embed embrace emerge emergency emission emit emotion emotional \
emphasis emphasize empire employ employee employer employment empty enable \
enact enclose encounter encourage encrypt encryption end endless endorse \
enemy energetic energy enforce engage engine engineer engineering enhance \
enjoy enormous enough enrich enroll ensure enter enterprise entertain \
entertainment enthusiasm enthusiastic entire entirely entitle entity \
entrance entry envelope environment environmental envy episode equal \
equally equation equip equipment equivalent era erase erect error escape \
escort especially essay essence essential establish establishment estate \
estimate eternal ethic ethical ethnic evacuate evade evaluate evaporate \
eve even evening event eventually ever every everybody everyday everyone \
everything everywhere evidence evident evil evoke evolve exact exactly \
exaggerate exam examination examine example exceed excel excellent except \
exception excess excessive exchange excite excitement exciting exclaim \
exclude excuse execute execution executive exercise exert exhaust exhibit \
exhibition exile exist existence exit exotic expand expansion expect \
expectation expel expend expense expensive experience experiment \
experimental expert expertise explain explanation explicit explode exploit \
explore explosion export expose exposure express expression extend \
extension extensive extent exterior external extinct extra extract \
extraordinary extreme extremely eye eyebrow fabric face facilitate \
facility fact faction factor factory faculty fade fail failure faint fair \
fairly fairy faith faithful fake fall false fame familiar family famous \
fan fancy fantastic fantasy far fare farewell farm farmer fashion fast \
fasten fat fatal fate father fatigue fault favor favorable favorite fax \
fear feasible feast feat feather feature february federal federation fee \
feed feedback feel feeling fellow female fence ferry fertile festival \
fetch fever few fiber fiction field fierce fifteen fifth fifty fight \
fighter figure file fill film filter final finally finance financial find \
finding fine finger finish finite fire firm firmly first fiscal fish fist \
fit fitness five fix fixed flag flame flash flat flavor flaw flee fleet \
flesh flexible flight fling flip float flock flood floor flora flourish \
flow flower flu fluid flush flute fly foam focus fog fold folk follow \
following fond food fool foolish foot football forbid force forecast \
forehead foreign foreigner foresee forest forever forge forget forgive fork \
form formal format formation former formula forth fortunate fortunately \
fortune forty forum forward fossil foster foul found foundation founder \
fountain four fourteen fourth fox fraction fragile fragment frame framework \
frank fraud free freedom freeze freight french frequent frequently fresh \
friday fridge friend friendly friendship fright frighten frog from front \
frost frown frozen fruit frustrate frustration fry fuel fulfill full fully \
fun function functional fund fundamental funding funeral funny fur \
furious furnace furnish furniture further furthermore fury fuse fusion \
future gadget gain galaxy gallery gallon gamble game gang gap garage \
garbage garden garlic garment gas gasoline gasp gate gather gauge gay \
gaze gear gender gene general generally generate generation generous \
genetic genius gentle gently genuine geography geometry germ gesture get \
ghost giant gift gifted giggle ginger giraffe girl girlfriend give glad \
glance glare glass gleam glide glimpse glitter globe gloom gloomy glory \
gloss glove glow glue goal goat god gold golden golf gone good goodbye \
goodness goods gorgeous gorilla gospel gossip got govern government \
governor grab grace graceful grade gradual gradually graduate grain gram \
grammar grand grandfather grandmother grant grape graph graphic grasp \
grass grateful grave gravel gravity gray graze grease great greatly greed \
greedy green greet greeting grey grid grief grill grim grin grind grip \
groan grocery groom groove gross ground group grove grow growth guarantee \
guard guardian guess guest guidance guide guideline guilt guilty guitar \
gulf gum gun gut guy gym habit habitat hail hair half hall halt ham \
hammer hand handful handle handsome hang happen happily happiness happy \
harbor hard hardly hardware harm harmful harmless harmony harness harsh \
harvest haste hat hatch hate hatred haul haunt have haven hawk hay hazard \
head headache headline headquarters heal health healthy heap hear hearing \
heart heat heaven heavy hedge heel height heir helicopter hell hello helm \
helmet help helpful helpless hemisphere hen hence herb herd here hero \
heroic hesitate hey hidden hide high highlight highly highway hike hill \
hint hip hire historian historic historical history hit hive hobby hockey \
hold holder hole holiday hollow holy home homeless homework honest \
honesty honey honor honorable hood hook hop hope hopeful hopeless horizon \
horizontal horn horrible horror horse hose hospital host hostage hostile \
hot hotel hour hourly house household housing hover how however huge hug \
hull hum human humanity humble humid humidity humor humorous hundred \
hunger hungry hunt hunter hurdle hurl hurricane hurry hurt husband hut \
hybrid hydrogen hygiene hymn hypothesis ice icon icy idea ideal identical \
identify identity ideology idiom idiot idle idol ignite ignorance ignorant \
ignore ill illegal illness illustrate illustration image imaginary \
imagination imagine imitate immediate immediately immense immigrant \
immigration immune impact impair impart impatient implement implication \
imply import importance important impose impossible impress impression \
impressive imprison improve improvement impulse in incentive inch incident \
incline include including income incorporate increase incredible indeed \
independent index indicate indication indicator indirect individual \
indoor induce industrial industry infant infect infection infer inferior \
infinite inflation influence inform informal information infrared \
infrastructure ingredient inhabit inherent inherit initial initially \
initiate initiative inject injure injury ink inland inmate inn inner \
innocent innovate innovation input inquire inquiry insect insert inside \
insight insist inspect inspection inspector inspire inspiration install \
installation instance instant instantly instead instinct institute \
institution instruct instruction instructor instrument insulate \
insurance insure intact integrate integrity intellect intellectual \
intelligence intelligent intend intense intensity intent intention \
interact interaction interest interesting interface interfere interior \
internal international internet interpret interpretation interrupt \
interval intervene interview intimate into introduce introduction \
invade invasion invent invention inventor invest investigate \
investigation investment investor invisible invite invitation invoke \
involve iron ironic irony irregular irrelevant island isolate issue item \
ivory jacket jail jam january jar jaw jazz jealous jeans jelly jet jewel \
jewelry job jog join joint joke jolly journal journalist journey joy \
judge judgment juice juicy july jump junction june jungle junior junk \
jury just justice justify keen keep keeper kernel kettle key keyboard \
kick kid kidnap kidney kill killer kilometer kind kindness king kingdom \
kiss kit kitchen kite kitten knee kneel knife knit knob knock knot know \
knowledge known label labor laboratory lace lack ladder lady lag lake lamb \
lame lamp land landing landlord landmark landscape lane language lantern \
lap laptop large largely laser last late lately later latin latter laugh \
laughter launch laundry law lawn lawsuit lawyer lay layer lazy lead leader \
leadership leaf league leak lean leap learn learner learning least \
leather leave lecture left leg legacy legal legend legendary legislation \
legitimate leisure lemon lend length lens leopard less lesson let letter \
level lever liability liable liberal liberty library license lid lie life \
lifestyle lifetime lift light lighting lightly lightning like likely limb \
limit limitation limited limp line linear linen linger link lion lip liquid \
list listen listener liter literal literally literary literature litter \
little live lively liver livestock living load loaf loan lobby local \
locate location lock locker lodge loft log logic logical lonely long \
longer look loop loose loosen lord lore lorry lose loss lost lot lottery \
loud loudly lounge love lovely lover loving low lower loyal loyalty luck \
lucky luggage lukewarm lump lunar lunch lung lure lush luxury lyric \
machine machinery mad madam magazine magic magical magnet magnetic \
magnificent magnitude maid mail mailbox main mainly maintain maintenance \
major majority make maker makeup male mall mammal man manage management \
manager mandate maneuver manner mansion manual manufacture map maple \
marathon marble march margin marine mark marker market marketing marriage \
married marry marsh marshal mask mass massive master mat match mate \
material math mathematics matter mature maximum may maybe mayor maze \
meadow meal mean meaning meaningful means meanwhile measure measurement \
meat mechanic mechanical mechanism medal media medical medicine medieval \
medium meet meeting melody melt member membership memo memorial memory \
mend mental mention menu merchant mercy mere merely merge merit merry \
mess message metal meter method metric microphone microscope microwave \
midday middle midnight midst might mighty mild mile military milk mill \
million mime mimic mind mine miner mineral minimal minimum minister \
ministry minor minority minus minute miracle mirror misery miss missile \
missing mission mist mistake mister misunderstand mix mixture mob mobile \
mock mode model moderate modern modest modify module moist moisture \
mold molecule moment momentum monarch monday money monitor monkey \
monopoly monster month monthly monument mood moon moral morale more \
morning mortal mortgage mosaic mosque mosquito most mostly motel mother \
motion motivate motivation motive motor motorcycle mount mountain mourn \
mouse mouth move movement movie much mud mug multiple multiply mummy \
municipal murder muscle museum mushroom music musical musician must \
mutual muzzle mysterious mystery myth nail naive naked name namely \
napkin narrate narrative narrow nation national native natural naturally \
nature naval navigate navigation navy near nearby nearly neat necessarily \
necessary necessity neck necklace need needle negative neglect negotiate \
neighbor neighborhood neither neon nephew nerve nervous nest net network \
neutral never nevertheless new newborn newly news newspaper next nice \
nickname niece night nightmare nine nineteen ninety ninth nitrogen noble \
nobody nod noise noisy nominal nominate none nonsense noodle noon nor \
normal normally north northern nose nostril not notably note notebook \
nothing notice notify notion noun novel november now nowadays nowhere \
nuclear nucleus nude nuisance numb number numerous nurse nursery nut \
nylon oak oar oasis oath obey object objection objective obligation oblige \
obscure observe observer obsession obstacle obtain obvious obviously \
occasion occasional occasionally occupation occupy occur ocean october \
odd odds odor off offend offense offensive offer office officer official \
often oil okay old olive olympic omega omission omit once one ongoing \
onion online only onto open opening openly opera operate operation \
operational operator opinion opponent opportunity oppose opposite \
opposition optic optical optimal optimism optimistic option optional oral \
orange orbit orchard orchestra order ordinary organ organic organism \
organization organize orient origin original originally ornament orphan \
other otherwise ought ounce our ours ourselves out outcome outdoor outer \
outfit outline outlook output outrage outset outside outstanding oval \
oven over overall overcome overflow overhead overlap overlook overnight \
overseas overtake overwhelm owe owl own owner ownership oxygen oyster \
pace pack package packet pad paddle page pain painful paint painter \
painting pair palace pale palm pan pancake panel panic pant panther \
pants paper parachute parade paradise paragraph parallel parcel pardon \
parent park parking parliament parrot part partial partially participant \
participate participation particular particularly partly partner \
partnership party pass passage passenger passion passionate passive \
passport password past pasta paste pastor pastry pat patch patent path \
pathetic patience patient patrol patron pattern pause pave pavement paw \
pay payment pea peace peaceful peach peak peanut pear pearl peasant \
pebble peculiar pedal pedestrian peek peel peer peg pen penalty pencil \
penguin peninsula penny pension people pepper per perceive percent \
percentage perception perch perfect perfectly perform performance \
performer perfume perhaps peril period periodic permanent permission \
permit persist person personal personality personally perspective \
persuade persuasion pest pet petal petition petrol petty phantom phase \
phenomenon philosophy phone photo photograph phrase physical physically \
physics piano pick pickle picnic picture pie piece pier pierce pig pigeon \
pile pilgrim pill pillar pillow pilot pin pinch pine pink pioneer pipe \
pirate pistol pit pitch pity pivot pixel pizza place plague plain plan \
plane planet plank planner plant plastic plate platform play player \
playground pleasant please pleased pleasure pledge plenty plot plow \
pluck plug plum plumber plump plunge plural plus pocket pod poem poet \
poetry point poison polar pole police policeman policy polish polite \
political politician politics poll pollute pollution polo pond pony pool \
poor pop popular popularity population porch pork port portable portion \
portrait portray pose position positive possess possession possibility \
possible possibly post postage postal poster postpone pot potato \
potential potentially pottery pouch poultry pound pour poverty powder \
power powerful practical practically practice praise pray prayer preach \
precede precious precise precisely predict prediction prefer preferable \
preference prefix pregnant prejudice preliminary premier premise premium \
prepare preparation prescribe presence present presentation preserve \
president presidential press pressure prestige presumably presume \
pretend pretty prevail prevent prevention previous previously prey price \
pride priest primarily primary prime primitive prince princess principal \
principle print printer prior priority prison prisoner privacy private \
privilege prize pro probable probably probe problem procedure proceed \
process processor proclaim produce producer product production \
productive profession professional professor profile profit profound \
program programmer progress prohibit project prominent promise promote \
promotion prompt prone pronounce pronunciation proof propaganda proper \
properly property prophet proportion proposal propose prose prospect \
prosper protect protection protective protest proud prove provide provider \
province provision provoke prudent psychology pub public publication \
publicity publicly publish publisher pudding puddle pull pulley pulp \
pulse pump pumpkin punch punctual punish punishment pupil puppy purchase \
pure purely purple purpose purse pursue pursuit push put puzzle pyramid \
qualify quality quantity quarrel quart quarter queen queer quest \
question questionnaire quick quickly quiet quietly quilt quit quite \
quiver quota quote rabbit race racial rack radar radial radiation radical \
radio radish radius raft rag rage raid rail railroad rain rainbow rainy \
raise rake rally ramble ramp ranch random randomly range rank ransom rap \
rapid rapidly rare rarely rash rat rate rather rating ratio rational \
rattle raw ray razor reach react reaction read reader readily reading \
ready real realistic reality realize really realm reap rear reason \
reasonable reasonably rebel recall receipt receive receiver recent \
recently reception recess recipe recipient recite reckon recognize \
recommend recommendation reconcile record recorder recover recovery \
recreation recruit rectangle recur red redeem reduce reduction reed \
reel refer referee reference refine reflect reflection reform refresh \
refrigerator refuge refugee refund refuse regard regarding regardless \
regime region regional register regret regular regularly regulate \
regulation reign reinforce reject relate related relation relationship \
relative relatively relax relay release relevant reliable relief relieve \
religion religious reluctant rely remain remainder remark remarkable \
remedy remember remind reminder remote removal remove render renew rent \
repair repay repeal repeat repeatedly repel repent replace replacement \
reply report reporter represent representative reproduce republic \
reputation request require requirement rescue research researcher \
resemble resent reserve reservoir reside residence resident residential \
resign resist resistance resolute resolution resolve resort resource \
respect respective respectively respond response responsibility \
responsible rest restaurant restore restrain restrict restriction \
result resume retail retain retire retreat retrieve return reveal \
revenge revenue reverse review revise revision revival revive revolt \
revolution revolutionary revolve reward rhythm rib ribbon rice rich rid \
riddle ride rider ridge ridiculous rifle rig right rigid rim ring rinse \
riot rip ripe ripple rise risk risky ritual rival river road roar roast \
rob robbery robot robust rock rocket rod role roll romance romantic roof \
room root rope rose rot rotate rotation rotten rough roughly round route \
routine row royal rub rubber rubbish rubble rude rug ruin rule ruler \
rumor run runner rural rush rust rusty ruthless sack sacred sacrifice sad \
saddle sadly sadness safe safely safety sag sage sail sailor saint salad \
salary sale salesman salmon salon salt salty salute salvage same sample \
sand sandal sandwich sane sanity sap sash satellite satisfaction satisfy \
saturday sauce saucer sauna sausage savage save saving savior saw say \
scale scalp scan scandal scanner scar scarce scarcely scare scared \
scarf scatter scene scenery scent schedule scheme scholar scholarship \
school science scientific scientist scissors scold scoop scope score \
scorn scout scramble scrap scrape scratch scream screen screw script \
scrub sculpture sea seal seam search season seat second secondary secret \
secretary section sector secular secure security see seed seek seem \
segment seize seldom select selection self selfish sell seller semester \
semi senate senator send sender senior sensation sense sensible \
sensitive sensitivity sentence sentiment separate separately september \
sequence serial series serious seriously servant serve server service \
session set setback setting settle settlement seven seventeen seventh \
seventy several severe severely sew sex shade shadow shaft shake shall \
shallow shame shape share shark sharp sharply shatter shave shawl she \
shed sheep sheer sheet shelf shell shelter shepherd sheriff shield shift \
shine shiny ship shirt shiver shock shoe shoot shop shore short \
shortly shot should shoulder shout shove shovel show shower shrink shrug \
shut shutter shy sibling sick sickness side siege sigh sight sign \
signal signature significant significantly silence silent silk silly \
silver similar similarly simple simplicity simplify simply simulate \
simultaneous sin since sincere sing singer single singular sink sip sir \
sister sit site situation six sixteen sixth sixty size skate skeleton \
sketch ski skill skilled skin skip skirt skull sky slab slack slam slap \
slate slave sled sleep sleepy sleeve slice slick slide slight slightly \
slim slime slip slipper slippery slope slot slow slowly slug slum slump \
small smart smash smell smile smirk smoke smooth smug snack snail snake \
snap snare snatch sneak sneeze sniff snore snow snowy snug soak soap \
soar sober soccer social society sock socket soda sofa soft softly soften \
soil solar soldier sole solely solemn solid solitary solo solution solve \
some somebody somehow someone something sometime sometimes somewhat \
somewhere son song sonic soon soothe sore sorrow sorry sort soul sound \
soup sour source south southern souvenir sovereign space spacious spade \
span spare spark sparkle sparrow spatial spawn speak speaker spear \
special specialist specialty species specific specifically specify \
specimen spectacle spectacular spectator spectrum speculate speech speed \
spell spelling spend sphere spice spicy spider spike spill spin spine \
spiral spirit spiritual spit spite splash splendid split spoil spoke \
sponge sponsor spoon sport spot spotlight spouse spout spray spread \
spring sprinkle sprint sprout spur spy squad square squash squat \
squeeze squirrel stab stable stack stadium staff stage stagger stain \
stair stake stale stalk stall stamp stance stand standard standing star \
starch stare stark start starter starve state statement static station \
stationary statistic statistical statue status stay steady steak steal \
steam steel steep steer stem step stereo stern stew stick sticky stiff \
still sting stink stir stitch stock stocking stomach stone stool stoop \
stop storage store stork storm stormy story stout stove straight strain \
strand strange stranger strap strategic strategy straw strawberry stray \
streak stream street strength strengthen stress stretch strict strictly \
stride strike string strip stripe strive stroke stroll strong strongly \
structure struggle stubborn stuck student studio study stuff stumble \
stump stun stunning stupid sturdy style subject subjective submarine \
submit subordinate subscribe subscription subsequent subsequently subset \
substance substantial substitute subtle subtract suburb subway succeed \
success successful successfully such suck sudden suddenly sue suffer \
sufficient sufficiently sugar suggest suggestion suit suitable suite \
sulfur sum summarize summary summer summit summon sun sunday sunlight \
sunny sunrise sunset sunshine super superb superior supermarket \
supervise supervision supper supply support supporter suppose suppress \
supreme sure surely surf surface surgeon surgery surplus surprise \
surprising surprisingly surrender surround survey survival survive \
survivor suspect suspend suspicion suspicious sustain swallow swamp swan \
swap swarm sway swear sweat sweater sweep sweet swell swift swim swing \
swipe swirl switch sword syllable symbol sympathetic sympathy symptom \
synonym syntax synthesis system systematic table tablet tackle tact tag \
tail tailor take tale talent talk tall tame tank tap tape target tariff \
task taste tasty tattoo tax taxi tea teach teacher team tear tease \
technical technique technology tedious teen teenager telegram telephone \
telescope television tell temper temperature temple temporary tempt ten \
tenant tend tendency tender tennis tense tension tent tenth tenure term \
terminal terminate terrible terribly terrific territory terror \
terrorism terrorist test testify testimony text textile texture than \
thank thankful thanks that the theater theft their them theme \
themselves then theology theoretical theory therapy there thereafter \
thereby therefore thermal thesis they thick thief thigh thin thing think \
thinking third thirst thirsty thirteen thirty this thorn thorough \
thoroughly those though thought thoughtful thousand thread threat \
threaten three threshold thrift thrill thrive throat throne through \
throughout throw thrust thumb thunder thursday thus tick ticket tide \
tidy tie tiger tight tighten tile till tilt timber time timely timer \
timetable timid tin tiny tip tire tired tissue title toast tobacco today \
toe together toil toilet token tolerance tolerant tolerate toll tomato \
tomb tomorrow ton tone tongue tonight too tool tooth top topic torch \
torment tornado torque torrent torture toss total totally touch tough \
tour tourism tourist tournament toward towel tower town toxic toy trace \
track tract tractor trade trademark tradition traditional traffic tragedy \
tragic trail train trainer training trait traitor tram tramp transfer \
transform transition translate translation transmission transmit \
transparent transport trap trash trauma travel tray tread treasure treat \
treatment treaty tree trek tremble tremendous trench trend trial triangle \
tribe tribunal tribute trick trigger trim trio trip triple triumph \
trivial troop trophy tropic tropical trouble troublesome trough trout \
truck true truly trumpet trunk trust trustee truth try tub tube tuck \
tuesday tug tulip tumble tumor tune tunnel turbine turkey turmoil turn \
turtle tutor twelve twenty twice twig twilight twin twist two type \
typical typically ugly ultimate ultimately umbrella unable unanimous \
unaware uncle uncomfortable uncommon unconscious uncover under undergo \
undergraduate underground underline underlying undermine underneath \
understand understanding undertake undo undoubtedly uneasy unemployed \
unemployment unexpected unfair unfortunate unfortunately unhappy \
uniform unify union unique unit unite united unity universal universe \
university unjust unknown unless unlike unlikely unlock unlucky \
unnecessary unpleasant unprecedented unpredictable unreasonable unrest \
unsafe unsatisfactory unseen unstable unusual unwanted unwilling up \
update upgrade uphold upon upper upright uproar upset upside upstairs \
upward urban urge urgent usage use used useful useless user usual usually \
utensil utility utilize utmost utter utterly vacant vacation vacuum \
vague vaguely valid validate valley valuable value valve van vanish \
vanity vapor variable variance variant variation varied variety various \
vary vast vault vegetable vehicle veil vein velocity velvet vendor \
venture venue verb verbal verdict verge verify verse version versus \
vertical very vessel vest veteran via viable vibrant vice vicious victim \
victory video view viewer vigor vigorous village villain vine vinegar \
vintage violate violation violence violent violet violin virtual virtue \
virus visa visible visibly vision visit visitor visual vital vivid \
vocabulary vocal voice void volcano volley voltage volume voluntary \
volunteer vomit vote voter vow vowel voyage vulgar vulnerable wad wafer \
wage wagon waist wait waiter waitress wake walk wall wallet walnut \
wander want war ward warehouse warfare warm warmth warn warning warp \
warrant warrior wary wash wasp waste watch water waterfall waterproof \
wave wax way weak weaken weakness wealth wealthy weapon wear weary \
weather weave web wedding wedge wednesday weed week weekend weekly weep \
weigh weight weird welcome weld welfare well west western wet whale \
wharf what whatever wheat wheel wheelchair when whenever where whereas \
whereby wherever whether which whichever while whip whirl whisper \
whistle white who whoever whole wholly whom whose why wick wicked wide \
widely widen width wife wild wilderness wildlife will willing willingness \
win wind window windy wine wing wink winner winter wipe wire wireless \
wisdom wise wish wit witch with withdraw within without witness witty \
wizard wolf woman wonder wonderful wood wooden wool word work worker \
workforce workout workplace workshop world worldwide worm worried worry \
worse worsen worst worth worthless worthy would wound wrap wrath wreck \
wrestle wrist write writer writing written wrong yard yarn yawn year \
yearly yearn yell yellow yes yesterday yet yield yoga yolk young younger \
youth zeal zero zinc zone zoo zoom";

/// Builds the frequency-prioritized English vocabulary list for Glide decoding.
/// Earlier words receive higher priors while preserving clean matching for common words like `answer`.
pub fn english_vocab() -> Vec<(String, f32)> {
    let mut seen = std::collections::HashSet::new();
    let words: Vec<&str> = COMMON_ENGLISH_WORDS
        .split_whitespace()
        .filter(|w| w.len() >= 2 && w.bytes().all(|b| b.is_ascii_lowercase()) && seen.insert(*w))
        .collect();
    let total = words.len().max(1) as f32;
    words
        .into_iter()
        .enumerate()
        .map(|(i, w)| {
            let prior = 0.62 - 0.48 * (i as f32 / total);
            (w.to_string(), prior)
        })
        .collect()
}
