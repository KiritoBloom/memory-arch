//! Zero-cost, non-destructive shadow coreference resolution.
//!
//! The resolver never rewrites the caller's text. It observes a turn, returns
//! the bindings it *would* apply ([`CorefResult`]) and records conservative
//! entity mentions so later turns can resolve pronouns such as "she" or "it".
//!
//! Design goals:
//! * zero false positives on existential / dummy pronouns,
//! * deterministic, allocation-light bookkeeping,
//! * strict `(namespace, session)` isolation behind a bounded ring buffer.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Turns retained per session (inclusive of the current turn).
const MAX_TURNS: u64 = 4;
/// Entities retained per session.
const MAX_ENTITIES: usize = 12;
/// Live sessions tracked at once.
const MAX_SESSIONS: usize = 512;
/// Bindings emitted for a single turn.
const MAX_BINDINGS: usize = 2;
/// Look-back window (turns) for person and location antecedents.
const PRONOUN_DISTANCE: u64 = 3;
/// Look-back window (turns) for the sole-neutral-person fallback.
const NEUTRAL_DISTANCE: u64 = 2;
/// Look-back window (turns) for thing / project antecedents.
const THING_DISTANCE: u64 = 2;

const FEMALE_CUES: &[&str] = &[
    "sister",
    "wife",
    "mom",
    "mother",
    "daughter",
    "girlfriend",
    "aunt",
    "grandma",
    "grandmother",
    "niece",
    "actress",
];

const MALE_CUES: &[&str] = &[
    "brother",
    "husband",
    "dad",
    "father",
    "son",
    "boyfriend",
    "uncle",
    "grandpa",
    "grandfather",
    "nephew",
    "actor",
];

const PERSON_ROLE_CUES: &[&str] = &[
    "friend",
    "colleague",
    "coworker",
    "boss",
    "manager",
    "partner",
    "mentor",
    "doctor",
    "dr",
];

const MODIFIERS: &[&str] = &[
    "older",
    "younger",
    "elder",
    "eldest",
    "youngest",
    "little",
    "big",
    "twin",
    "dear",
    "lovely",
    "best",
    "close",
    "former",
    "baby",
    "step",
    "beloved",
    "late",
    "kind",
    "sweet",
    "talented",
    "favourite",
    "favorite",
];

const DETERMINERS: &[&str] = &[
    "my", "our", "your", "his", "her", "their", "the", "these", "those", "its",
];

const PLURAL_NOUNS: &[&str] = &[
    "parents",
    "kids",
    "children",
    "coworkers",
    "colleagues",
    "friends",
    "siblings",
    "cousins",
    "neighbors",
    "neighbours",
    "teammates",
    "relatives",
    "team",
    "engineers",
    "group",
    "family",
    "crew",
    "staff",
    "squad",
];

const LOCATIVE_CUES: &[&str] = &[
    "in", "to", "at", "from", "near", "visited", "into", "inside", "toward", "towards", "via",
    "across", "around",
];

const PERSON_PREPOSITIONS: &[&str] = &[
    "with",
    "for",
    "about",
    "by",
    "met",
    "told",
    "asked",
    "saw",
    "married",
    "dated",
    "hired",
    "thanked",
    "greeted",
    "called",
    "alongside",
    "beside",
];

const SENTENCE_VERB_CUES: &[&str] = &["with", "met", "told", "asked", "saw"];

const EXISTENTIAL_AFTER: &[&str] = &[
    "is", "are", "was", "were", "will", "has", "have", "had", "seems", "seem", "isn't", "aren't",
    "wasn't", "weren't",
];

const IDIOMATIC_THERE_BEFORE: &[&str] = &["out", "up", "down", "over", "around", "back", "right"];

const DUMMY_IT_AFTER: &[&str] = &[
    "is", "was", "will", "would", "seems", "seem", "feels", "looks", "sounds", "makes", "takes",
    "hurts", "depends", "rains", "snows", "been", "great", "good", "bad", "hard", "easy", "fine",
    "ok", "okay", "true", "nice", "fun", "weird", "funny", "clear", "obvious", "a", "an", "the",
    "so", "very", "too", "really", "just", "not", "going", "time", "raining", "snowing", "worth",
    "has", "had", "isn't", "wasn't", "aren't", "weren't", "doesn't", "don't", "didn't", "won't",
    "wouldn't",
];

const IDIOMATIC_IT_BEFORE: &[&str] = &[
    "about", "on", "for", "worth", "did", "made", "of", "at", "with", "in", "to", "from",
];

const CONTRACTION_BASES: &[&str] = &[
    "it", "that", "there", "he", "she", "who", "what", "here", "this", "let",
];

const FEMALE_NAMES: &[&str] = &[
    "elena",
    "maya",
    "sarah",
    "caroline",
    "melanie",
    "alice",
    "emma",
    "sofia",
    "sophia",
    "hannah",
    "olivia",
    "ava",
    "isabella",
    "mia",
    "charlotte",
    "amelia",
    "harper",
    "evelyn",
    "abigail",
    "emily",
    "elizabeth",
    "ella",
    "madison",
    "scarlett",
    "victoria",
    "aria",
    "chloe",
    "camila",
    "penelope",
    "layla",
    "lillian",
    "nora",
    "zoey",
    "mila",
    "aubrey",
    "hazel",
    "violet",
    "aurora",
    "savannah",
    "audrey",
    "brooklyn",
    "bella",
    "claire",
    "skylar",
    "lucy",
    "paisley",
    "everly",
    "anna",
    "kennedy",
    "allison",
    "gabriella",
    "madelyn",
    "adeline",
    "sadie",
    "hailey",
    "nova",
    "julia",
    "rachel",
    "natalie",
    "zoe",
    "leah",
    "naomi",
    "ruth",
    "esther",
    "miriam",
    "rebecca",
    "jessica",
    "ashley",
    "amanda",
    "stephanie",
    "nicole",
    "megan",
    "erin",
    "kate",
    "katie",
    "laura",
    "lauren",
    "clara",
    "fiona",
    "irene",
    "lydia",
    "nina",
    "paula",
    "rosa",
    "sara",
    "teresa",
    "valerie",
    "yara",
    "amara",
    "priya",
    "anika",
    "divya",
    "fatima",
    "aisha",
    "leila",
    "nadia",
    "ingrid",
    "astrid",
    "greta",
    "helga",
    "petra",
    "bianca",
    "lucia",
    "valentina",
    "paloma",
    "isabel",
    "carmen",
    "marisol",
    "esperanza",
    "mei",
    "yuki",
    "sakura",
    "hana",
    "ayesha",
    "zara",
    "tessa",
    "willa",
    "juno",
    "sloane",
    "piper",
    "delilah",
    "diana",
    "doris",
    "edith",
    "eileen",
    "elaine",
    "florence",
    "gloria",
    "harriet",
    "helen",
    "hilda",
    "jean",
    "joan",
    "josephine",
    "joyce",
    "judith",
    "judy",
    "katherine",
    "kathleen",
    "kristen",
    "louise",
    "margaret",
    "maria",
    "martha",
    "maureen",
    "mildred",
    "monica",
    "nancy",
    "olga",
    "pamela",
    "pauline",
    "priscilla",
    "rita",
    "roberta",
    "sally",
    "sandra",
    "sharon",
    "sheila",
    "shirley",
    "sylvia",
    "tamara",
    "tina",
    "veronica",
    "wanda",
    "whitney",
    "yvonne",
    "zofia",
    "anya",
    "katya",
    "lena",
    "natalia",
    "svetlana",
    "brianna",
    "caitlin",
    "chelsea",
    "courtney",
    "danielle",
    "gabriela",
    "jasmine",
    "jennifer",
    "kelsey",
    "kimberly",
    "kristina",
    "leslie",
    "lindsay",
    "miranda",
    "molly",
    "paige",
    "renee",
    "sabrina",
    "samantha",
    "stacey",
    "tanya",
    "tiffany",
    "tracy",
    "vanessa",
    "wendy",
];

const MALE_NAMES: &[&str] = &[
    "marcus",
    "david",
    "john",
    "liam",
    "noah",
    "alex",
    "daniel",
    "sam",
    "ryan",
    "ben",
    "benjamin",
    "michael",
    "james",
    "william",
    "henry",
    "ethan",
    "lucas",
    "mason",
    "logan",
    "jacob",
    "jackson",
    "aiden",
    "owen",
    "caleb",
    "nathan",
    "isaac",
    "adam",
    "andrew",
    "anthony",
    "christopher",
    "joshua",
    "matthew",
    "nicholas",
    "patrick",
    "peter",
    "robert",
    "thomas",
    "timothy",
    "victor",
    "vincent",
    "walter",
    "xavier",
    "zachary",
    "aaron",
    "austin",
    "blake",
    "brian",
    "bruce",
    "carl",
    "charles",
    "colin",
    "craig",
    "derek",
    "douglas",
    "eric",
    "evan",
    "frank",
    "gabriel",
    "george",
    "gerald",
    "greg",
    "harold",
    "ian",
    "ivan",
    "jason",
    "jeff",
    "jeremy",
    "jesse",
    "joel",
    "jordan",
    "julian",
    "justin",
    "keith",
    "kenneth",
    "kevin",
    "kyle",
    "leo",
    "louis",
    "luke",
    "marco",
    "mark",
    "martin",
    "max",
    "miles",
    "neil",
    "oliver",
    "oscar",
    "paul",
    "philip",
    "ralph",
    "raymond",
    "richard",
    "roger",
    "ronald",
    "russell",
    "scott",
    "sean",
    "seth",
    "simon",
    "stephen",
    "steven",
    "stuart",
    "ted",
    "terry",
    "todd",
    "travis",
    "trevor",
    "tyler",
    "wade",
    "wayne",
    "wesley",
    "wyatt",
    "yusuf",
    "omar",
    "raj",
    "arjun",
    "hiro",
    "kai",
    "mateo",
    "diego",
    "carlos",
    "miguel",
    "jose",
    "lars",
    "sven",
    "hans",
    "klaus",
    "pierre",
    "ahmed",
    "mohammad",
    "dmitri",
    "nikolai",
    "sergio",
    "rafael",
    "andre",
    "bruno",
    "felix",
    "hugo",
    "jasper",
    "milo",
    "otis",
    "rex",
    "theo",
    "toby",
    "zane",
    "alan",
    "albert",
    "arthur",
    "barry",
    "bernard",
    "bradley",
    "brent",
    "cedric",
    "curtis",
    "dale",
    "dean",
    "dennis",
    "donald",
    "dustin",
    "edgar",
    "edward",
    "elliot",
    "ernest",
    "eugene",
    "frederick",
    "gordon",
    "graham",
    "gregory",
    "howard",
    "hugh",
    "jared",
    "jerome",
    "kurt",
    "lawrence",
    "leonard",
    "lester",
    "lewis",
    "malcolm",
    "marshall",
    "marvin",
    "maurice",
    "milton",
    "norman",
    "perry",
    "randall",
    "reginald",
    "rodney",
    "ross",
    "roy",
    "stanley",
    "terrance",
    "tony",
    "vernon",
    "wallace",
    "warren",
    "wendell",
    "winston",
];

const IGNORED_CAPITALIZED: &[&str] = &[
    "i",
    "i'm",
    "i've",
    "i'll",
    "i'd",
    "my",
    "mine",
    "our",
    "ours",
    "your",
    "yours",
    "his",
    "her",
    "hers",
    "their",
    "theirs",
    "its",
    "it",
    "it's",
    "he",
    "she",
    "him",
    "they",
    "them",
    "we",
    "us",
    "you",
    "me",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "what",
    "who",
    "whom",
    "whose",
    "which",
    "where",
    "when",
    "why",
    "how",
    "the",
    "a",
    "an",
    "and",
    "but",
    "or",
    "so",
    "because",
    "if",
    "then",
    "than",
    "also",
    "however",
    "although",
    "though",
    "while",
    "since",
    "after",
    "before",
    "until",
    "whenever",
    "maybe",
    "perhaps",
    "please",
    "thanks",
    "thank",
    "sorry",
    "well",
    "just",
    "still",
    "very",
    "really",
    "not",
    "no",
    "yes",
    "yeah",
    "yep",
    "nope",
    "okay",
    "ok",
    "hi",
    "hello",
    "hey",
    "good",
    "great",
    "nice",
    "sure",
    "fine",
    "right",
    "today",
    "tomorrow",
    "yesterday",
    "tonight",
    "now",
    "later",
    "soon",
    "last",
    "next",
    "week",
    "weekend",
    "month",
    "year",
    "morning",
    "afternoon",
    "evening",
    "night",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mon",
    "tue",
    "tues",
    "wed",
    "thu",
    "thur",
    "thurs",
    "fri",
    "sat",
    "sun",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
    "christmas",
    "easter",
    "thanksgiving",
    "english",
    "french",
    "spanish",
    "german",
    "italian",
    "portuguese",
    "russian",
    "chinese",
    "japanese",
    "korean",
    "arabic",
    "hindi",
    "dutch",
    "swedish",
    "polish",
    "turkish",
    "greek",
    "latin",
    "rust",
    "python",
    "javascript",
    "typescript",
    "java",
    "golang",
    "go",
    "c",
    "c++",
    "sql",
    "html",
    "css",
    "react",
    "vue",
    "svelte",
    "node",
    "npm",
    "cargo",
    "git",
    "github",
    "linux",
    "windows",
    "macos",
    "android",
    "ios",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "api",
    "http",
    "https",
    "json",
    "yaml",
    "ai",
    "ml",
    "gpu",
    "cpu",
    "llm",
    "usa",
    "uk",
    "eu",
    "un",
    "nato",
    "fbi",
    "cia",
    "nasa",
    "project",
    "team",
    "company",
    "office",
    "city",
    "town",
    "country",
    "river",
    "lake",
    "mountain",
    "street",
    "road",
    "park",
    "school",
    "university",
    "college",
    "hospital",
    "church",
    "museum",
    "hotel",
    "restaurant",
    "cafe",
    "shop",
    "store",
    "bank",
    "airport",
    "station",
    "beach",
    "island",
    "forest",
    "desert",
    "valley",
    "hill",
];

/// Resolution policy for a single turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CorefMode {
    /// Resolve pronouns against previously recorded antecedents.
    #[default]
    Auto,
    /// Track antecedents but never emit bindings.
    Off,
}

impl CorefMode {
    /// Stable lowercase identifier used in configs and wire formats.
    pub fn as_str(&self) -> &'static str {
        match self {
            CorefMode::Auto => "auto",
            CorefMode::Off => "off",
        }
    }

    /// Parse a mode string; anything unrecognised falls back to [`CorefMode::Auto`].
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => CorefMode::Off,
            _ => CorefMode::Auto,
        }
    }
}

/// One resolved (mention, antecedent) pair for a single turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorefBinding {
    pub mention: String,
    pub referent: String,
}

/// Non-destructive resolution output: bindings plus a compact context hint.
#[derive(Debug, Clone, Default)]
pub struct CorefResult {
    pub bindings: Vec<CorefBinding>,
    pub resolved_context: Option<String>,
}

/// Per-`(namespace, session)` bounded discourse ring.
#[derive(Debug, Default)]
pub struct DiscourseTracker {
    sessions: HashMap<(String, String), SessionState>,
}

#[derive(Debug, Default)]
struct SessionState {
    turn_seq: u64,
    entities: VecDeque<Entity>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntityKind {
    Female,
    Male,
    Plural,
    Location,
    Thing,
    NeutralPerson,
}

#[derive(Debug, Clone)]
struct Entity {
    kind: EntityKind,
    text: String,
    turn_seq: u64,
}

#[derive(Debug, Clone)]
struct Token {
    text: String,
    clean: String,
    sentence_start: bool,
}

impl DiscourseTracker {
    /// Resolve pronouns in `text` against earlier turns, then record this turn.
    ///
    /// `text` is never mutated; the caller keeps the verbatim text and may use
    /// [`CorefResult::resolved_context`] as an optional shadow hint.
    pub fn resolve_and_record(
        &mut self,
        namespace: &str,
        session_id: &str,
        speaker: &str,
        text: &str,
        mode: CorefMode,
    ) -> CorefResult {
        let key = (namespace.to_lowercase(), session_id.to_string());
        if !self.sessions.contains_key(&key) {
            self.ensure_capacity();
        }

        let state = self.sessions.entry(key).or_default();
        state.turn_seq = state.turn_seq.saturating_add(1);
        let cur = state.turn_seq;
        prune_turns(state, cur);

        let body = strip_speaker_prefix(text, speaker);

        let bindings = if mode == CorefMode::Off {
            Vec::new()
        } else {
            resolve_mentions(state, body, cur)
        };

        let resolved_context = if bindings.is_empty() {
            None
        } else {
            Some(format!(
                "[context: {}]",
                bindings
                    .iter()
                    .map(|b| format!("{}={}", b.mention, b.referent))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        };

        for (kind, entity_text) in extract_entities(body) {
            record_entity(state, kind, entity_text, cur);
        }

        CorefResult {
            bindings,
            resolved_context,
        }
    }

    /// Drop every entity recorded for one `(namespace, session)` pair.
    pub fn clear_session(&mut self, namespace: &str, session_id: &str) {
        self.sessions
            .remove(&(namespace.to_lowercase(), session_id.to_string()));
    }

    /// Drop every session belonging to `namespace` (case-insensitive).
    pub fn clear_namespace(&mut self, namespace: &str) {
        let ns = namespace.to_lowercase();
        self.sessions.retain(|(key_ns, _), _| key_ns != &ns);
    }

    fn ensure_capacity(&mut self) {
        if self.sessions.len() < MAX_SESSIONS {
            return;
        }
        let oldest = self
            .sessions
            .iter()
            .min_by_key(|(_, state)| state.turn_seq)
            .map(|(key, _)| key.clone());
        if let Some(key) = oldest {
            self.sessions.remove(&key);
        }
    }
}

fn prune_turns(state: &mut SessionState, cur: u64) {
    while state
        .entities
        .front()
        .map_or(false, |e| cur.saturating_sub(e.turn_seq) >= MAX_TURNS)
    {
        state.entities.pop_front();
    }
}

fn record_entity(state: &mut SessionState, kind: EntityKind, text: String, cur: u64) {
    if text.is_empty() {
        return;
    }
    state
        .entities
        .retain(|e| !(e.kind == kind && e.text.eq_ignore_ascii_case(&text)));
    state.entities.push_back(Entity {
        kind,
        text,
        turn_seq: cur,
    });
    while state.entities.len() > MAX_ENTITIES {
        state.entities.pop_front();
    }
}

fn latest(
    state: &SessionState,
    kinds: &[EntityKind],
    cur: u64,
    max_distance: u64,
) -> Option<String> {
    state
        .entities
        .iter()
        .rev()
        .find(|e| {
            let distance = cur.saturating_sub(e.turn_seq);
            distance >= 1 && distance <= max_distance && kinds.contains(&e.kind)
        })
        .map(|e| e.text.clone())
}

fn sole_neutral(state: &SessionState, cur: u64) -> Option<String> {
    let mut found: Option<&Entity> = None;
    for entity in state.entities.iter().rev() {
        let distance = cur.saturating_sub(entity.turn_seq);
        if distance < 1 || distance > NEUTRAL_DISTANCE || entity.kind != EntityKind::NeutralPerson {
            continue;
        }
        match found {
            None => found = Some(entity),
            Some(previous) if previous.text.eq_ignore_ascii_case(&entity.text) => {}
            Some(_) => return None,
        }
    }
    found.map(|e| e.text.clone())
}

fn resolve_mentions(state: &SessionState, body: &str, cur: u64) -> Vec<CorefBinding> {
    let toks = tokenize(body);
    let mut bindings: Vec<CorefBinding> = Vec::new();
    let mut i = 0usize;

    while i < toks.len() {
        if bindings.len() >= MAX_BINDINGS {
            break;
        }
        let mention = toks[i].text.clone();
        let mut advance = 1usize;

        match toks[i].clean.as_str() {
            "she" | "her" | "hers" => {
                if let Some(referent) = latest(state, &[EntityKind::Female], cur, PRONOUN_DISTANCE)
                    .or_else(|| sole_neutral(state, cur))
                {
                    push_binding(&mut bindings, body, &mention, referent);
                }
            }
            "he" | "him" | "his" => {
                if let Some(referent) = latest(state, &[EntityKind::Male], cur, PRONOUN_DISTANCE)
                    .or_else(|| sole_neutral(state, cur))
                {
                    push_binding(&mut bindings, body, &mention, referent);
                }
            }
            "they" | "them" | "their" => {
                if let Some(referent) = latest(state, &[EntityKind::Plural], cur, PRONOUN_DISTANCE)
                    .or_else(|| sole_neutral(state, cur))
                {
                    push_binding(&mut bindings, body, &mention, referent);
                }
            }
            "there" | "there's" | "there're" | "there'd" => {
                if !is_existential_there(&toks, i) {
                    if let Some(referent) =
                        latest(state, &[EntityKind::Location], cur, PRONOUN_DISTANCE)
                    {
                        push_binding(&mut bindings, body, &mention, referent);
                    }
                }
            }
            "it" | "its" | "it's" => {
                if !is_dummy_it(&toks, i) {
                    if let Some(referent) = latest(state, &[EntityKind::Thing], cur, THING_DISTANCE)
                    {
                        push_binding(&mut bindings, body, &mention, referent);
                    }
                }
            }
            "that" => {
                if let Some(next) = toks.get(i + 1) {
                    let pair = format!("{} {}", toks[i].text, next.text);
                    match next.clean.as_str() {
                        "project" | "company" => {
                            if let Some(referent) =
                                latest(state, &[EntityKind::Thing], cur, THING_DISTANCE)
                            {
                                push_binding(&mut bindings, body, &pair, referent);
                            }
                            advance = 2;
                        }
                        "place" => {
                            if let Some(referent) =
                                latest(state, &[EntityKind::Location], cur, PRONOUN_DISTANCE)
                            {
                                push_binding(&mut bindings, body, &pair, referent);
                            }
                            advance = 2;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        i += advance;
    }

    bindings
}

fn push_binding(bindings: &mut Vec<CorefBinding>, body: &str, mention: &str, referent: String) {
    if bindings.len() >= MAX_BINDINGS || mention.is_empty() || referent.is_empty() {
        return;
    }
    if contains_phrase(body, &referent) {
        return;
    }
    if bindings
        .iter()
        .any(|b| b.mention.eq_ignore_ascii_case(mention))
    {
        return;
    }
    bindings.push(CorefBinding {
        mention: mention.to_string(),
        referent,
    });
}

fn is_existential_there(toks: &[Token], i: usize) -> bool {
    let clean = toks[i].clean.as_str();
    if matches!(clean, "there's" | "there're" | "there'd") {
        return true;
    }
    if i > 0 && IDIOMATIC_THERE_BEFORE.contains(&toks[i - 1].clean.as_str()) {
        return true;
    }
    match toks.get(i + 1).map(|t| t.clean.as_str()) {
        Some(word) => EXISTENTIAL_AFTER.contains(&word),
        None => false,
    }
}

fn is_dummy_it(toks: &[Token], i: usize) -> bool {
    if i > 0 && IDIOMATIC_IT_BEFORE.contains(&toks[i - 1].clean.as_str()) {
        return true;
    }
    let clean = toks[i].clean.as_str();
    match toks.get(i + 1).map(|t| t.clean.as_str()) {
        Some(word) if clean == "it" || clean == "it's" => DUMMY_IT_AFTER.contains(&word),
        _ => false,
    }
}

fn extract_entities(body: &str) -> Vec<(EntityKind, String)> {
    let toks = tokenize(body);
    if toks.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<(EntityKind, String)> = Vec::new();
    let mut consumed = vec![false; toks.len()];

    extract_relational(&toks, &mut consumed, &mut out);
    extract_plurals(&toks, &mut consumed, &mut out);
    extract_things(&toks, &mut consumed, &mut out);
    extract_locations(&toks, &mut consumed, &mut out);
    extract_bare_names(&toks, &mut consumed, &mut out);

    out
}

fn named_antecedent(toks: &[Token], consumed: &[bool], cue: usize) -> Option<usize> {
    let next = cue + 1;
    if next >= toks.len() || toks[next].sentence_start {
        return None;
    }
    if !consumed[next] && is_name_candidate(&toks[next]) {
        return Some(next);
    }

    let after = cue + 2;
    if after < toks.len()
        && !toks[after].sentence_start
        && MODIFIERS.contains(&toks[next].clean.as_str())
        && !consumed[after]
        && is_name_candidate(&toks[after])
    {
        return Some(after);
    }

    None
}

fn extract_relational(toks: &[Token], consumed: &mut [bool], out: &mut Vec<(EntityKind, String)>) {
    for i in 0..toks.len() {
        if consumed[i] {
            continue;
        }
        let clean = toks[i].clean.as_str();
        let is_female = FEMALE_CUES.contains(&clean) || clean == "she";
        let is_male = MALE_CUES.contains(&clean) || clean == "he";
        let is_role = PERSON_ROLE_CUES.contains(&clean);
        if !is_female && !is_male && !is_role {
            continue;
        }

        match named_antecedent(toks, consumed, i) {
            Some(j) => {
                consumed[j] = true;
                let name = toks[j].text.clone();
                if is_female {
                    out.push((EntityKind::Female, name));
                } else if is_male {
                    out.push((EntityKind::Male, name));
                } else {
                    let kind =
                        first_name_gender(&toks[j].clean).unwrap_or(EntityKind::NeutralPerson);
                    out.push((kind, name));
                }
            }
            None => {
                if clean == "she" || clean == "he" {
                    continue;
                }
                let kind = if is_female {
                    EntityKind::Female
                } else if is_male {
                    EntityKind::Male
                } else {
                    EntityKind::NeutralPerson
                };
                out.push((kind, clean.to_string()));
            }
        }
    }
}

fn extract_plurals(toks: &[Token], consumed: &mut [bool], out: &mut Vec<(EntityKind, String)>) {
    for i in 0..toks.len() {
        if !consumed[i] && DETERMINERS.contains(&toks[i].clean.as_str()) {
            if let Some(next) = toks.get(i + 1) {
                if !consumed[i + 1] && PLURAL_NOUNS.contains(&next.clean.as_str()) {
                    consumed[i + 1] = true;
                    out.push((EntityKind::Plural, next.text.to_lowercase()));
                }
            }
        }

        if i + 2 < toks.len()
            && !consumed[i]
            && !consumed[i + 2]
            && toks[i + 1].clean == "and"
            && is_capitalized(&toks[i].text)
            && is_capitalized(&toks[i + 2].text)
            && !is_ignored_capitalized(&toks[i].clean)
            && !is_ignored_capitalized(&toks[i + 2].clean)
            && first_name_gender(&toks[i].clean).is_some()
            && first_name_gender(&toks[i + 2].clean).is_some()
        {
            let text = format!("{} and {}", toks[i].text, toks[i + 2].text);
            consumed[i] = true;
            consumed[i + 2] = true;
            out.push((EntityKind::Plural, text));
        }
    }
}

fn extract_things(toks: &[Token], consumed: &mut [bool], out: &mut Vec<(EntityKind, String)>) {
    for i in 0..toks.len() {
        let clean = toks[i].clean.as_str();
        let start = if matches!(clean, "joined" | "using" | "built" | "launched") {
            Some(i + 1)
        } else if clean == "working" && toks.get(i + 1).map_or(false, |t| t.clean == "at") {
            Some(i + 2)
        } else if clean == "migrated" && toks.get(i + 1).map_or(false, |t| t.clean == "to") {
            Some(i + 2)
        } else if matches!(clean, "bought" | "ordered")
            && toks
                .get(i + 1)
                .map_or(false, |t| matches!(t.clean.as_str(), "a" | "an"))
        {
            Some(i + 2)
        } else if clean == "project" {
            Some(i + 1)
        } else {
            None
        };

        if let Some(start) = start {
            if let Some((text, last)) = capitalized_phrase(toks, &*consumed, start) {
                for slot in consumed.iter_mut().take(last + 1).skip(start) {
                    *slot = true;
                }
                out.push((EntityKind::Thing, text));
            }
        }
    }
}

fn extract_locations(toks: &[Token], consumed: &mut [bool], out: &mut Vec<(EntityKind, String)>) {
    for i in 0..toks.len() {
        if !LOCATIVE_CUES.contains(&toks[i].clean.as_str()) {
            continue;
        }
        if let Some((text, last)) = capitalized_phrase(toks, &*consumed, i + 1) {
            let head = text.split_whitespace().next().unwrap_or("").to_lowercase();
            if first_name_gender(&head).is_some() {
                continue;
            }
            for slot in consumed.iter_mut().take(last + 1).skip(i + 1) {
                *slot = true;
            }
            out.push((EntityKind::Location, text));
        }
    }
}

fn extract_bare_names(toks: &[Token], consumed: &mut [bool], out: &mut Vec<(EntityKind, String)>) {
    for i in 0..toks.len() {
        if consumed[i] {
            continue;
        }
        let tok = &toks[i];
        if !is_capitalized(&tok.text) || is_ignored_capitalized(&tok.clean) {
            continue;
        }

        let previous = if i > 0 {
            Some(toks[i - 1].clean.as_str())
        } else {
            None
        };

        if tok.sentence_start {
            if !previous.map_or(false, |word| SENTENCE_VERB_CUES.contains(&word)) {
                continue;
            }
            out.push((
                first_name_gender(&tok.clean).unwrap_or(EntityKind::NeutralPerson),
                tok.text.clone(),
            ));
            consumed[i] = true;
            continue;
        }

        if let Some(kind) = first_name_gender(&tok.clean) {
            out.push((kind, tok.text.clone()));
            consumed[i] = true;
        } else if previous.map_or(false, |word| PERSON_PREPOSITIONS.contains(&word)) {
            out.push((EntityKind::NeutralPerson, tok.text.clone()));
            consumed[i] = true;
        }
    }
}

fn capitalized_phrase(toks: &[Token], consumed: &[bool], from: usize) -> Option<(String, usize)> {
    if from >= toks.len() || toks[from].sentence_start || consumed[from] {
        return None;
    }
    if !is_name_candidate(&toks[from]) {
        return None;
    }

    let mut text = toks[from].text.clone();
    let mut last = from;

    if let Some(next) = toks.get(from + 1) {
        if !next.sentence_start && !consumed[from + 1] && is_name_candidate(next) {
            text.push(' ');
            text.push_str(&next.text);
            last = from + 1;
        }
    }

    Some((text, last))
}

fn first_name_gender(name: &str) -> Option<EntityKind> {
    if FEMALE_NAMES.contains(&name) {
        Some(EntityKind::Female)
    } else if MALE_NAMES.contains(&name) {
        Some(EntityKind::Male)
    } else {
        None
    }
}

fn is_name_candidate(tok: &Token) -> bool {
    is_capitalized(&tok.text)
        && tok.clean.chars().count() >= 2
        && !is_ignored_capitalized(&tok.clean)
}

fn is_ignored_capitalized(clean: &str) -> bool {
    IGNORED_CAPITALIZED.contains(&clean)
}

fn is_capitalized(text: &str) -> bool {
    text.chars().next().map_or(false, |c| c.is_uppercase())
}

fn strip_speaker_prefix<'a>(text: &'a str, speaker: &str) -> &'a str {
    let speaker = speaker.trim();
    if speaker.is_empty() {
        return text;
    }

    let trimmed = text.trim_start();
    let Some(head) = trimmed.get(..speaker.len()) else {
        return text;
    };
    if head.to_lowercase() != speaker.to_lowercase() {
        return text;
    }

    let rest = &trimmed[speaker.len()..];
    match rest.trim_start().strip_prefix(':') {
        Some(after) => after.trim_start(),
        None => text,
    }
}

fn contains_phrase(haystack: &str, needle: &str) -> bool {
    let hay = haystack.to_lowercase();
    let needle = needle.trim().to_lowercase();
    if needle.is_empty() {
        return false;
    }

    let mut from = 0usize;
    while let Some(pos) = hay[from..].find(&needle) {
        let start = from + pos;
        let end = start + needle.len();
        let before_ok = start == 0
            || !hay[..start]
                .chars()
                .last()
                .map_or(false, |c| c.is_alphanumeric());
        let after_ok = end >= hay.len()
            || !hay[end..]
                .chars()
                .next()
                .map_or(false, |c| c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        from = start + needle.len().max(1);
    }

    false
}

fn tokenize(text: &str) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut start: Option<usize> = None;
    let mut pending_end = true;

    for (idx, ch) in text.char_indices() {
        if is_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
            continue;
        }
        if let Some(s) = start.take() {
            push_token(&mut out, &text[s..idx], pending_end);
            pending_end = false;
        }
        if matches!(ch, '.' | '!' | '?' | '\n' | ';') {
            pending_end = true;
        }
    }

    if let Some(s) = start {
        push_token(&mut out, &text[s..], pending_end);
    }

    out
}

fn push_token(out: &mut Vec<Token>, raw: &str, sentence_start: bool) {
    let token = make_token(raw, sentence_start);
    if !token.clean.is_empty() {
        out.push(token);
    }
}

fn make_token(raw: &str, sentence_start: bool) -> Token {
    let text = raw.trim_matches(|c: char| !c.is_alphanumeric()).to_string();
    let lower = text.to_lowercase();
    let clean = strip_possessive(&lower)
        .map(|base| base.to_string())
        .unwrap_or_else(|| lower.clone());

    Token {
        text,
        clean,
        sentence_start,
    }
}

fn strip_possessive(lower: &str) -> Option<&str> {
    let base = lower
        .strip_suffix("'s")
        .or_else(|| lower.strip_suffix("\u{2019}s"))?;
    if CONTRACTION_BASES.contains(&base) {
        None
    } else {
        Some(base)
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '\'' || c == '\u{2019}' || c == '-'
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observer() -> DiscourseTracker {
        DiscourseTracker::default()
    }

    fn has_binding(result: &CorefResult, mention: &str, referent: &str) -> bool {
        result
            .bindings
            .iter()
            .any(|b| b.mention == mention && b.referent == referent)
    }

    fn pairs(result: &CorefResult) -> Vec<(String, String)> {
        result
            .bindings
            .iter()
            .map(|b| (b.mention.clone(), b.referent.clone()))
            .collect()
    }

    #[test]
    fn resolves_female_and_location() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena just moved to Lisbon.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "She started a bakery there.",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "She", "Elena"));
        assert!(has_binding(&r, "there", "Lisbon"));
        assert_eq!(
            r.resolved_context.as_deref(),
            Some("[context: She=Elena, there=Lisbon]")
        );
    }

    #[test]
    fn resolves_male_to_thing_via_that_company() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My brother Marcus joined Stripe.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "He likes working at that company.",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "He", "Marcus"));
        assert!(has_binding(&r, "that company", "Stripe"));
    }

    #[test]
    fn resolves_it_to_recent_thing() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My brother Marcus joined Stripe.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "He loves it", CorefMode::Auto);
        assert!(has_binding(&r, "He", "Marcus"));
        assert!(has_binding(&r, "it", "Stripe"));
    }

    #[test]
    fn resolves_plural_group() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My parents are visiting from Chicago.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "They arrive Friday.", CorefMode::Auto);
        assert!(has_binding(&r, "They", "parents"));
    }

    #[test]
    fn resolves_plural_from_conjunction() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "Alex and Sam moved in.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "They unpacked.", CorefMode::Auto);
        assert!(has_binding(&r, "They", "Alex and Sam"));
    }

    #[test]
    fn existential_there_is_never_resolved() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I moved to Lisbon.", CorefMode::Auto);

        let a = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "There is a bug in the router",
            CorefMode::Auto,
        );
        assert!(a.bindings.is_empty(), "got {:?}", pairs(&a));

        let b = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "There's a coffee shop nearby",
            CorefMode::Auto,
        );
        assert!(b.bindings.is_empty(), "got {:?}", pairs(&b));
    }

    #[test]
    fn idiomatic_out_there_is_ignored() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I moved to Lisbon.", CorefMode::Auto);
        let r = t.resolve_and_record("ns", "s1", "user", "It is cold out there.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn dummy_it_is_never_resolved() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I joined Stripe.", CorefMode::Auto);

        for text in ["It is raining", "It's been great", "It makes sense"] {
            let r = t.resolve_and_record("ns", "s1", "user", text, CorefMode::Auto);
            assert!(r.bindings.is_empty(), "{text} -> {:?}", pairs(&r));
        }
    }

    #[test]
    fn idiomatic_it_phrases_are_ignored() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I joined Stripe.", CorefMode::Auto);
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "Was it worth it? I made it.",
            CorefMode::Auto,
        );
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn speaker_prefix_is_not_an_antecedent() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "Caroline",
            "Caroline: My grandma lives in Sweden.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "Caroline",
            "Caroline: She gave me a necklace",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "She", "grandma"));
        assert!(!has_binding(&r, "She", "Caroline"));
    }

    #[test]
    fn speaker_prefix_without_matching_speaker_is_safe() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "Caroline: My grandma lives in Sweden.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "Caroline: She gave me a necklace",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "She", "grandma"));
        assert!(!has_binding(&r, "She", "Caroline"));
    }

    #[test]
    fn referent_already_in_text_is_skipped() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena is a baker.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "She met Elena at the cafe",
            CorefMode::Auto,
        );
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn self_containment_guard_is_case_insensitive() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena is a baker.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "elena called, so she left.",
            CorefMode::Auto,
        );
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn antecedents_expire_after_three_turns() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Auto,
        );
        for filler in ["ok", "right", "sure"] {
            t.resolve_and_record("ns", "s1", "user", filler, CorefMode::Auto);
        }
        let r = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn things_expire_after_two_turns() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I joined Stripe.", CorefMode::Auto);
        t.resolve_and_record("ns", "s1", "user", "ok", CorefMode::Auto);
        t.resolve_and_record("ns", "s1", "user", "sure", CorefMode::Auto);
        let r = t.resolve_and_record("ns", "s1", "user", "It broke.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn sessions_are_isolated() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s2", "user", "She arrived.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn namespaces_are_isolated() {
        let mut t = observer();
        t.resolve_and_record(
            "ns1",
            "s1",
            "user",
            "My brother Marcus moved in.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns2", "s1", "user", "He arrived.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn off_mode_returns_empty_result_but_keeps_tracking() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Off,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Off);
        assert!(r.bindings.is_empty());
        assert!(r.resolved_context.is_none());

        let r = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Auto);
        assert!(has_binding(&r, "She", "Elena"));
    }

    #[test]
    fn unicode_and_emoji_mentions_are_safe() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s9",
            "user",
            "My sister Zo\u{eb} \u{1f469}\u{200d}\u{1f373} moved to Z\u{fc}rich \u{1f389}",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s9",
            "user",
            "She loves it there \u{1f60a}",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "She", "Zo\u{eb}"), "got {:?}", pairs(&r));
        assert!(has_binding(&r, "there", "Z\u{fc}rich"));
    }

    #[test]
    fn possessives_resolve_like_base_pronoun() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "My wife Dana sings.", CorefMode::Auto);
        let r = t.resolve_and_record("ns", "s1", "user", "The award is hers.", CorefMode::Auto);
        assert!(has_binding(&r, "hers", "Dana"));
    }

    #[test]
    fn role_cue_uses_first_name_table() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My friend Maya is a pilot.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "She flies often.", CorefMode::Auto);
        assert!(has_binding(&r, "She", "Maya"));
    }

    #[test]
    fn unknown_role_name_falls_back_to_sole_neutral() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My friend Bartholomew is a pilot.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "He flies often.", CorefMode::Auto);
        assert!(has_binding(&r, "He", "Bartholomew"));
    }

    #[test]
    fn ambiguous_neutrals_are_not_guessed() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My friend Bartholomew is here.",
            CorefMode::Auto,
        );
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My friend Cornelius is here.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "They arrived.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));
    }

    #[test]
    fn that_place_resolves_location() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I moved to Lisbon.", CorefMode::Auto);
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "I want to go back to that place.",
            CorefMode::Auto,
        );
        assert!(has_binding(&r, "that place", "Lisbon"));
    }

    #[test]
    fn that_project_resolves_thing() {
        let mut t = observer();
        t.resolve_and_record("ns", "s1", "user", "I joined Stripe.", CorefMode::Auto);
        let r = t.resolve_and_record("ns", "s1", "user", "I love that project.", CorefMode::Auto);
        assert!(has_binding(&r, "that project", "Stripe"));
    }

    #[test]
    fn bindings_are_capped_at_two() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena joined Stripe in Lisbon.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "She went there with it.",
            CorefMode::Auto,
        );
        assert_eq!(r.bindings.len(), 2, "got {:?}", pairs(&r));
    }

    #[test]
    fn clear_session_drops_only_one_session() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Auto,
        );
        t.resolve_and_record(
            "ns",
            "s2",
            "user",
            "My sister Maya moved in.",
            CorefMode::Auto,
        );

        t.clear_session("ns", "s1");

        let r1 = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Auto);
        assert!(r1.bindings.is_empty(), "got {:?}", pairs(&r1));

        let r2 = t.resolve_and_record("ns", "s2", "user", "She left.", CorefMode::Auto);
        assert!(has_binding(&r2, "She", "Maya"));
    }

    #[test]
    fn clear_namespace_drops_every_session() {
        let mut t = observer();
        t.resolve_and_record(
            "ns",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Auto,
        );
        t.resolve_and_record(
            "other",
            "s1",
            "user",
            "My sister Maya moved in.",
            CorefMode::Auto,
        );

        t.clear_namespace("NS");

        let r = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Auto);
        assert!(r.bindings.is_empty(), "got {:?}", pairs(&r));

        let kept = t.resolve_and_record("other", "s1", "user", "She left.", CorefMode::Auto);
        assert!(has_binding(&kept, "She", "Maya"));
    }

    #[test]
    fn namespace_lookup_is_case_insensitive() {
        let mut t = observer();
        t.resolve_and_record(
            "NS",
            "s1",
            "user",
            "My sister Elena moved in.",
            CorefMode::Auto,
        );
        let r = t.resolve_and_record("ns", "s1", "user", "She left.", CorefMode::Auto);
        assert!(has_binding(&r, "She", "Elena"));
    }

    #[test]
    fn mode_round_trips_through_str_and_serde() {
        assert_eq!(CorefMode::default(), CorefMode::Auto);
        assert_eq!(CorefMode::Auto.as_str(), "auto");
        assert_eq!(CorefMode::Off.as_str(), "off");
        assert_eq!(CorefMode::from_str(" OFF "), CorefMode::Off);
        assert_eq!(CorefMode::from_str("bogus"), CorefMode::Auto);
        assert_eq!(serde_json::to_string(&CorefMode::Off).unwrap(), "\"off\"");
        assert_eq!(
            serde_json::from_str::<CorefMode>("\"auto\"").unwrap(),
            CorefMode::Auto
        );
    }

    #[test]
    fn binding_serde_shape_is_stable() {
        let binding = CorefBinding {
            mention: "She".to_string(),
            referent: "Elena".to_string(),
        };
        let json = serde_json::to_string(&binding).unwrap();
        assert_eq!(json, "{\"mention\":\"She\",\"referent\":\"Elena\"}");
    }

    #[test]
    fn text_is_never_mutated() {
        let mut t = observer();
        let text = String::from("My sister Elena moved to Lisbon.");
        let original = text.clone();
        t.resolve_and_record("ns", "s1", "user", &text, CorefMode::Auto);
        assert_eq!(text, original);
    }

    #[test]
    fn speaker_prefix_stripping_is_exact() {
        assert_eq!(
            strip_speaker_prefix("Caroline: hello there", "Caroline"),
            "hello there"
        );
        assert_eq!(
            strip_speaker_prefix("caroline :  hello", "Caroline"),
            "hello"
        );
        assert_eq!(
            strip_speaker_prefix("Carol met Caroline", "Caroline"),
            "Carol met Caroline"
        );
        assert_eq!(strip_speaker_prefix("Zo\u{eb}: hi", "Zo\u{eb}"), "hi");
    }

    #[test]
    fn resolved_context_is_none_without_bindings() {
        let mut t = observer();
        let r = t.resolve_and_record("ns", "s1", "user", "Nothing to see here.", CorefMode::Auto);
        assert!(r.bindings.is_empty());
        assert!(r.resolved_context.is_none());
    }

    #[test]
    fn entity_ring_stays_bounded() {
        let mut t = observer();
        for i in 0..10 {
            let text = format!("My sister Name{} moved to City{}.", i, i);
            t.resolve_and_record("ns", "s1", "user", &text, CorefMode::Auto);
        }
        let state = t
            .sessions
            .get(&("ns".to_string(), "s1".to_string()))
            .unwrap();
        assert!(state.entities.len() <= MAX_ENTITIES);
        assert_eq!(state.turn_seq, 10);
    }
}
