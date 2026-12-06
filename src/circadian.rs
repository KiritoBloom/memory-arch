//! Idle-aware circadian scheduling: learns an agent's quiet hours from
//! local-time activity, then decides whether a daily, weekly or full
//! sleep run may start right now.

use chrono::{DateTime, Duration, SecondsFormat, Timelike, Utc};
use serde::{Deserialize, Serialize};

const DEFAULT_QUIET_START: u8 = 2;
const DEFAULT_QUIET_END: u8 = 6;
const MIN_EVENTS_FOR_LEARNING: u64 = 8;
const DEFAULT_WINDOW_HOURS: usize = 4;
const NOCTURNAL_ANCHORS: [usize; 5] = [2, 3, 4, 5, 6];

/// Which consolidation pass a readiness check recommends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SleepHorizon {
    #[default]
    Daily,
    Weekly,
    Full,
}

impl SleepHorizon {
    pub fn as_str(&self) -> &'static str {
        match self {
            SleepHorizon::Daily => "daily",
            SleepHorizon::Weekly => "weekly",
            SleepHorizon::Full => "full",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "weekly" => SleepHorizon::Weekly,
            "full" => SleepHorizon::Full,
            _ => SleepHorizon::Daily,
        }
    }
}

/// What caused a sleep run to be considered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SleepTrigger {
    #[default]
    Manual,
    Cron,
    Agent,
}

impl SleepTrigger {
    pub fn as_str(&self) -> &'static str {
        match self {
            SleepTrigger::Manual => "manual",
            SleepTrigger::Cron => "cron",
            SleepTrigger::Agent => "agent",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cron" => SleepTrigger::Cron,
            "agent" => SleepTrigger::Agent,
            _ => SleepTrigger::Manual,
        }
    }
}

/// Persisted scheduling preferences for one namespace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepScheduleConfig {
    pub namespace: String,
    pub enabled: bool,
    pub idle_minutes: i64,
    pub preferred_quiet_start_hour: Option<u8>,
    pub preferred_quiet_end_hour: Option<u8>,
    pub min_hours_between_daily: i64,
    pub min_days_between_weekly: i64,
    pub timezone_offset_minutes: i32,
    pub updated_at: String,
}

impl Default for SleepScheduleConfig {
    fn default() -> Self {
        Self {
            namespace: "default".to_string(),
            enabled: true,
            idle_minutes: 90,
            preferred_quiet_start_hour: None,
            preferred_quiet_end_hour: None,
            min_hours_between_daily: 20,
            min_days_between_weekly: 6,
            timezone_offset_minutes: 0,
            updated_at: now_rfc3339(),
        }
    }
}

/// Verdict of a readiness check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SleepReadiness {
    ReadyDaily,
    ReadyWeekly,
    ReadyDailyAndWeekly,
    Disabled,
    DeferredUserActive {
        minutes_since_last: i64,
        required_idle_minutes: i64,
    },
    DeferredTooSoon {
        hours_remaining: f64,
    },
    DeferredOutsideQuietWindow {
        current_hour: u8,
        quiet_start: u8,
        quiet_end: u8,
    },
}

impl SleepReadiness {
    pub fn is_ready(&self) -> bool {
        matches!(
            self,
            SleepReadiness::ReadyDaily
                | SleepReadiness::ReadyWeekly
                | SleepReadiness::ReadyDailyAndWeekly
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            SleepReadiness::ReadyDaily => "ready_daily",
            SleepReadiness::ReadyWeekly => "ready_weekly",
            SleepReadiness::ReadyDailyAndWeekly => "ready_daily_and_weekly",
            SleepReadiness::Disabled => "disabled",
            SleepReadiness::DeferredUserActive { .. } => "deferred_user_active",
            SleepReadiness::DeferredTooSoon { .. } => "deferred_too_soon",
            SleepReadiness::DeferredOutsideQuietWindow { .. } => "deferred_outside_quiet_window",
        }
    }

    pub fn recommended_horizon(&self) -> Option<SleepHorizon> {
        match self {
            SleepReadiness::ReadyDaily => Some(SleepHorizon::Daily),
            SleepReadiness::ReadyWeekly => Some(SleepHorizon::Weekly),
            SleepReadiness::ReadyDailyAndWeekly => Some(SleepHorizon::Full),
            _ => None,
        }
    }
}

/// Snapshot of a namespace's rhythm and the current readiness verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircadianProfile {
    pub hourly_activity: Vec<u32>,
    pub learned_quiet_start_hour: u8,
    pub learned_quiet_end_hour: u8,
    pub last_user_activity_at: Option<String>,
    pub idle_minutes_now: i64,
    pub readiness: SleepReadiness,
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn parse_rfc3339(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn circular_hour_distance(a: usize, b: usize) -> usize {
    let diff = (a % 24).abs_diff(b % 24);
    diff.min(24 - diff)
}

/// Distance from a candidate window start to the nocturnal 02:00-06:00 band.
fn nocturnal_distance(start: usize) -> usize {
    NOCTURNAL_ANCHORS
        .iter()
        .map(|anchor| circular_hour_distance(start, *anchor))
        .min()
        .unwrap_or(0)
}

/// Learn the quietest circular `window_hours` band of the day.
///
/// Falls back to 02:00-06:00 when there is not enough signal, and
/// breaks ties toward the nocturnal hours.
pub fn learn_quiet_window(hourly: &[u32; 24], window_hours: usize) -> (u8, u8) {
    let total: u64 = hourly.iter().map(|&count| u64::from(count)).sum();
    if total < MIN_EVENTS_FOR_LEARNING {
        return (DEFAULT_QUIET_START, DEFAULT_QUIET_END);
    }

    let width = window_hours.clamp(1, 12);
    let mut best_start = 0usize;
    let mut best_sum = u64::MAX;
    let mut best_distance = usize::MAX;

    for start in 0..24usize {
        let mut sum = 0u64;
        for offset in 0..width {
            sum += u64::from(hourly[(start + offset) % 24]);
        }
        let distance = nocturnal_distance(start);
        if sum < best_sum || (sum == best_sum && distance < best_distance) {
            best_sum = sum;
            best_distance = distance;
            best_start = start;
        }
    }

    (best_start as u8, ((best_start + width) % 24) as u8)
}

/// Whether `hour` falls inside `start..end`, supporting midnight wrap and
/// treating equal bounds as a full-day window.
pub fn is_hour_in_window(hour: u8, start: u8, end: u8) -> bool {
    let hour = hour % 24;
    let start = start % 24;
    let end = end % 24;
    if start == end {
        return true;
    }
    if start < end {
        hour >= start && hour < end
    } else {
        hour >= start || hour < end
    }
}

fn local_hour(now: DateTime<Utc>, offset: Duration) -> u8 {
    ((now + offset).hour() % 24) as u8
}

fn hours_since(now: DateTime<Utc>, raw: Option<&str>) -> Option<f64> {
    raw.and_then(parse_rfc3339)
        .map(|dt| (now - dt).num_seconds() as f64 / 3600.0)
}

fn round_hundredths(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn assess_readiness(
    now: DateTime<Utc>,
    local_hour: u8,
    idle_minutes_now: i64,
    span_days: f64,
    last_daily_at: Option<&str>,
    last_weekly_at: Option<&str>,
    quiet_start: u8,
    quiet_end: u8,
    cfg: &SleepScheduleConfig,
) -> SleepReadiness {
    if !cfg.enabled {
        return SleepReadiness::Disabled;
    }

    if idle_minutes_now < cfg.idle_minutes {
        return SleepReadiness::DeferredUserActive {
            minutes_since_last: idle_minutes_now.max(0),
            required_idle_minutes: cfg.idle_minutes,
        };
    }

    let hours_since_daily = hours_since(now, last_daily_at);
    let hours_since_weekly = hours_since(now, last_weekly_at);

    let daily_due = match hours_since_daily {
        Some(hours) => hours >= cfg.min_hours_between_daily as f64,
        None => true,
    };

    let weekly_due = match hours_since_weekly {
        Some(hours) => hours >= cfg.min_days_between_weekly as f64 * 24.0,
        None => {
            if last_daily_at.is_some() {
                true
            } else {
                span_days >= cfg.min_days_between_weekly as f64
            }
        }
    };

    let horizon = match (daily_due, weekly_due) {
        (true, true) => SleepReadiness::ReadyDailyAndWeekly,
        (true, false) => SleepReadiness::ReadyDaily,
        (false, true) => SleepReadiness::ReadyWeekly,
        (false, false) => {
            let mut remaining = f64::MAX;
            if let Some(hours) = hours_since_daily {
                remaining = remaining.min((cfg.min_hours_between_daily as f64 - hours).max(0.0));
            }
            if let Some(hours) = hours_since_weekly {
                let required = cfg.min_days_between_weekly as f64 * 24.0;
                remaining = remaining.min((required - hours).max(0.0));
            }
            let hours_remaining = if remaining == f64::MAX {
                0.0
            } else {
                remaining
            };
            return SleepReadiness::DeferredTooSoon {
                hours_remaining: round_hundredths(hours_remaining),
            };
        }
    };

    if !is_hour_in_window(local_hour, quiet_start, quiet_end) {
        return SleepReadiness::DeferredOutsideQuietWindow {
            current_hour: local_hour,
            quiet_start,
            quiet_end,
        };
    }

    horizon
}

/// Build the current circadian profile and readiness verdict.
pub fn compute_circadian_profile(
    user_timestamps: &[String],
    last_daily_at: Option<&str>,
    last_weekly_at: Option<&str>,
    now: chrono::DateTime<chrono::Utc>,
    cfg: &SleepScheduleConfig,
) -> CircadianProfile {
    let offset = Duration::minutes(i64::from(cfg.timezone_offset_minutes));
    let mut hourly = [0u32; 24];
    let mut earliest: Option<DateTime<Utc>> = None;
    let mut latest: Option<DateTime<Utc>> = None;

    for raw in user_timestamps {
        let Some(stamp) = parse_rfc3339(raw) else {
            continue;
        };
        let hour = ((stamp + offset).hour() % 24) as usize;
        hourly[hour] = hourly[hour].saturating_add(1);

        earliest = Some(match earliest {
            Some(current) => current.min(stamp),
            None => stamp,
        });
        if stamp <= now {
            latest = Some(match latest {
                Some(current) => current.max(stamp),
                None => stamp,
            });
        }
    }

    let idle_minutes_now = match latest {
        Some(stamp) => (now - stamp).num_minutes().max(0),
        None => i64::MAX,
    };

    let span_days = match (earliest, latest) {
        (Some(first), Some(last)) => (last - first).num_seconds() as f64 / 86_400.0,
        _ => 0.0,
    };

    let (quiet_start, quiet_end) =
        match (cfg.preferred_quiet_start_hour, cfg.preferred_quiet_end_hour) {
            (Some(start), Some(end)) if start < 24 && end < 24 => (start, end),
            _ => learn_quiet_window(&hourly, DEFAULT_WINDOW_HOURS),
        };

    let current_hour = local_hour(now, offset);
    let readiness = assess_readiness(
        now,
        current_hour,
        idle_minutes_now,
        span_days,
        last_daily_at,
        last_weekly_at,
        quiet_start,
        quiet_end,
        cfg,
    );

    CircadianProfile {
        hourly_activity: hourly.to_vec(),
        learned_quiet_start_hour: quiet_start,
        learned_quiet_end_hour: quiet_end,
        last_user_activity_at: latest.map(|stamp| stamp.to_rfc3339_opts(SecondsFormat::Secs, true)),
        idle_minutes_now,
        readiness,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};

    fn at(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(year, month, day, hour, minute, 0)
            .single()
            .expect("valid timestamp")
    }

    fn counts(hours: &[usize], value: u32) -> [u32; 24] {
        let mut hourly = [0u32; 24];
        for hour in hours {
            hourly[*hour % 24] = value;
        }
        hourly
    }

    fn quiet_cfg() -> SleepScheduleConfig {
        SleepScheduleConfig {
            preferred_quiet_start_hour: Some(2),
            preferred_quiet_end_hour: Some(6),
            ..SleepScheduleConfig::default()
        }
    }

    #[test]
    fn sparse_data_defaults_to_nocturnal_window() {
        let hourly = [0u32; 24];
        assert_eq!(learn_quiet_window(&hourly, 4), (2, 6));

        let sparse = counts(&[9, 10, 11], 1);
        assert_eq!(learn_quiet_window(&sparse, 4), (2, 6));
    }

    #[test]
    fn daytime_work_pattern_learns_early_morning() {
        let hourly = counts(&[9, 10, 11, 12, 13, 14, 15, 16, 17], 4);
        assert_eq!(learn_quiet_window(&hourly, 4), (2, 6));
    }

    #[test]
    fn night_owl_pattern_learns_post_dawn() {
        let hourly = counts(&[21, 22, 23, 0, 1, 2, 3, 4, 5], 3);
        let learned = learn_quiet_window(&hourly, 4);
        assert!(
            learned == (6, 10) || learned == (7, 11),
            "unexpected quiet window {learned:?}"
        );
    }

    #[test]
    fn midnight_wrap_window_is_detected() {
        let busy: Vec<usize> = (3..=22).collect();
        let hourly = counts(&busy, 1);
        assert_eq!(learn_quiet_window(&hourly, 4), (23, 3));
    }

    #[test]
    fn window_contains_normal_hours() {
        assert!(is_hour_in_window(2, 2, 6));
        assert!(is_hour_in_window(5, 2, 6));
        assert!(!is_hour_in_window(6, 2, 6));
        assert!(!is_hour_in_window(1, 2, 6));
    }

    #[test]
    fn window_contains_midnight_wrap_hours() {
        assert!(is_hour_in_window(23, 22, 4));
        assert!(is_hour_in_window(0, 22, 4));
        assert!(is_hour_in_window(3, 22, 4));
        assert!(!is_hour_in_window(4, 22, 4));
        assert!(!is_hour_in_window(12, 22, 4));
    }

    #[test]
    fn window_with_equal_bounds_allows_every_hour() {
        for hour in 0..24u8 {
            assert!(is_hour_in_window(hour, 5, 5));
            assert!(is_hour_in_window(hour, 0, 0));
        }
    }

    #[test]
    fn active_user_defers_sleep() {
        let now = at(2026, 3, 10, 12, 0);
        let recent = at(2026, 3, 10, 11, 45);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[recent.to_rfc3339()], None, None, now, &cfg);

        assert_eq!(profile.idle_minutes_now, 15);
        assert_eq!(
            profile.readiness,
            SleepReadiness::DeferredUserActive {
                minutes_since_last: 15,
                required_idle_minutes: 90,
            }
        );
        assert!(!profile.readiness.is_ready());
        assert_eq!(profile.readiness.label(), "deferred_user_active");
        assert_eq!(profile.readiness.recommended_horizon(), None);
    }

    #[test]
    fn recent_daily_run_defers_as_too_soon() {
        let now = at(2026, 3, 10, 2, 30);
        let daily = at(2026, 3, 9, 22, 30);
        let weekly = at(2026, 3, 9, 0, 0);
        let cfg = quiet_cfg();
        let profile = compute_circadian_profile(
            &[daily.to_rfc3339()],
            Some(&daily.to_rfc3339()),
            Some(&weekly.to_rfc3339()),
            now,
            &cfg,
        );

        match profile.readiness {
            SleepReadiness::DeferredTooSoon { hours_remaining } => {
                assert!(
                    (hours_remaining - 16.0).abs() < 0.01,
                    "expected ~16h remaining, got {hours_remaining}"
                );
            }
            other => panic!("expected deferred_too_soon, got {other:?}"),
        }
    }

    #[test]
    fn daytime_local_hour_defers_outside_quiet_window() {
        let now = at(2026, 3, 10, 12, 0);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[], None, None, now, &cfg);

        assert_eq!(
            profile.readiness,
            SleepReadiness::DeferredOutsideQuietWindow {
                current_hour: 14,
                quiet_start: 2,
                quiet_end: 6,
            }
        );
        assert_eq!(profile.readiness.label(), "deferred_outside_quiet_window");
    }

    #[test]
    fn nocturnal_local_hour_is_ready_with_timezone_offset() {
        let now = at(2026, 3, 10, 1, 0);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[], None, None, now, &cfg);

        assert_eq!(profile.readiness, SleepReadiness::ReadyDaily);
        assert!(profile.readiness.is_ready());
        assert_eq!(
            profile.readiness.recommended_horizon(),
            Some(SleepHorizon::Daily)
        );
    }

    #[test]
    fn weekly_only_is_reported_after_a_week() {
        let now = at(2026, 3, 10, 1, 0);
        let daily = at(2026, 3, 10, 0, 0);
        let weekly = at(2026, 3, 3, 0, 0);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(
            &[],
            Some(&daily.to_rfc3339()),
            Some(&weekly.to_rfc3339()),
            now,
            &cfg,
        );

        assert_eq!(profile.readiness, SleepReadiness::ReadyWeekly);
        assert_eq!(
            profile.readiness.recommended_horizon(),
            Some(SleepHorizon::Weekly)
        );
    }

    #[test]
    fn both_horizons_are_ready_after_a_long_gap() {
        let first = at(2026, 3, 1, 9, 0);
        let last = at(2026, 3, 9, 9, 0);
        let now = at(2026, 3, 10, 1, 0);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(
            &[first.to_rfc3339(), last.to_rfc3339()],
            None,
            None,
            now,
            &cfg,
        );

        assert_eq!(profile.readiness, SleepReadiness::ReadyDailyAndWeekly);
        assert_eq!(
            profile.readiness.recommended_horizon(),
            Some(SleepHorizon::Full)
        );
        assert_eq!(profile.readiness.label(), "ready_daily_and_weekly");
    }

    #[test]
    fn disabled_config_short_circuits_readiness() {
        let now = at(2026, 3, 10, 1, 0);
        let cfg = SleepScheduleConfig {
            enabled: false,
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[], None, None, now, &cfg);

        assert_eq!(profile.readiness, SleepReadiness::Disabled);
        assert!(!profile.readiness.is_ready());
        assert_eq!(profile.readiness.recommended_horizon(), None);
    }

    #[test]
    fn profile_uses_timezone_shifted_buckets_and_latest_activity() {
        let now = at(2026, 3, 10, 12, 0);
        let late = at(2026, 3, 9, 23, 30);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[late.to_rfc3339()], None, None, now, &cfg);

        assert_eq!(profile.hourly_activity.len(), 24);
        assert_eq!(profile.hourly_activity[1], 1);
        assert_eq!(profile.idle_minutes_now, 12 * 60 + 30);
        assert!(profile.last_user_activity_at.is_some());
        assert_eq!(profile.learned_quiet_start_hour, 2);
        assert_eq!(profile.learned_quiet_end_hour, 6);
    }

    #[test]
    fn empty_history_has_unbounded_idle() {
        let now = at(2026, 3, 10, 12, 0);
        let cfg = SleepScheduleConfig {
            timezone_offset_minutes: 120,
            ..quiet_cfg()
        };
        let profile = compute_circadian_profile(&[], None, None, now, &cfg);

        assert_eq!(profile.idle_minutes_now, i64::MAX);
        assert!(profile.last_user_activity_at.is_none());
        assert!(profile.hourly_activity.iter().all(|count| *count == 0));
    }

    #[test]
    fn learned_window_is_used_when_preferences_are_unset() {
        let now = at(2026, 3, 10, 12, 0);
        let mut stamps = Vec::new();
        for day in 1..=3 {
            for hour in [9, 10, 11, 14, 15, 16] {
                stamps.push(at(2026, 3, day, hour, 0).to_rfc3339());
            }
        }
        let cfg = SleepScheduleConfig::default();
        let profile = compute_circadian_profile(&stamps, None, None, now, &cfg);

        assert_eq!(profile.learned_quiet_start_hour, 2);
        assert_eq!(profile.learned_quiet_end_hour, 6);
    }

    #[test]
    fn enum_strings_round_trip() {
        for horizon in [
            SleepHorizon::Daily,
            SleepHorizon::Weekly,
            SleepHorizon::Full,
        ] {
            assert_eq!(SleepHorizon::from_str(horizon.as_str()), horizon);
        }
        for trigger in [
            SleepTrigger::Manual,
            SleepTrigger::Cron,
            SleepTrigger::Agent,
        ] {
            assert_eq!(SleepTrigger::from_str(trigger.as_str()), trigger);
        }
        assert_eq!(SleepHorizon::from_str("WEEKLY"), SleepHorizon::Weekly);
        assert_eq!(SleepTrigger::from_str("unknown"), SleepTrigger::Manual);
        assert_eq!(SleepHorizon::default(), SleepHorizon::Daily);
        assert_eq!(SleepTrigger::default(), SleepTrigger::Manual);
    }

    #[test]
    fn readiness_serializes_with_status_tag() {
        let deferred = SleepReadiness::DeferredOutsideQuietWindow {
            current_hour: 14,
            quiet_start: 2,
            quiet_end: 6,
        };
        let json = serde_json::to_string(&deferred).expect("serializable");
        assert!(json.contains("\"status\":\"deferred_outside_quiet_window\""));

        let round_trip: SleepReadiness = serde_json::from_str(&json).expect("deserializable");
        assert_eq!(round_trip, deferred);
    }
}
