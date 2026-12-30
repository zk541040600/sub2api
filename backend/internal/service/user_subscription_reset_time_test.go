package service

import (
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/timezone"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// 开通日、首次使用和手动重置的具体时刻都不能改变下个周一的刷新时间。
func TestWeeklyResetTime_MondayMidnight(t *testing.T) {
	monday := time.Date(2027, 1, 4, 0, 0, 0, 0, timezone.Location())
	for _, previous := range []time.Time{
		monday.AddDate(0, 0, -7),
		monday.AddDate(0, 0, -4).Add(9 * time.Hour),
		monday.Add(-time.Second).UTC(),
	} {
		sub := &UserSubscription{
			StartsAt:          monday.AddDate(0, 0, -7).Add(12 * time.Hour),
			ExpiresAt:         monday.AddDate(0, 0, 30),
			WeeklyWindowStart: ptrTime(previous),
		}
		require.Equal(t, monday, *sub.WeeklyResetTime())
		require.False(t, sub.NeedsWeeklyResetAt(monday.Add(-time.Nanosecond)))
		require.True(t, sub.NeedsWeeklyResetAt(monday.UTC()))
		sub.ExpiresAt = monday
		require.False(t, sub.NeedsWeeklyResetAt(monday))
	}
}

func TestWeeklyWindow_DisplayBeforeFirstRequest(t *testing.T) {
	monday := time.Date(2027, 1, 4, 0, 0, 0, 0, timezone.Location())
	subs := []UserSubscription{{
		ExpiresAt:         monday.AddDate(0, 0, 30),
		WeeklyWindowStart: ptrTime(monday.AddDate(0, 0, -20)),
		WeeklyUsageUSD:    900,
	}, {
		ExpiresAt:         monday.AddDate(0, 0, 30),
		WeeklyWindowStart: &monday,
		WeeklyUsageUSD:    42,
	}, {}}
	normalizeExpiredWindowsAt(subs, monday.Add(6*time.Hour))
	require.Equal(t, monday, *subs[0].WeeklyWindowStart)
	require.Zero(t, subs[0].WeeklyUsageUSD)
	require.Equal(t, monday.AddDate(0, 0, 7), *subs[0].WeeklyResetTime())
	require.Equal(t, 42.0, subs[1].WeeklyUsageUSD)
	require.Nil(t, subs[2].WeeklyWindowStart)
	require.Nil(t, subs[2].WeeklyResetTime())
}

// 月额度仍然从开通时刻起算。
func TestMonthlyResetTime_LegacyMidnightAnchor_UsesStartsAt(t *testing.T) {
	startsAt := time.Date(2026, 7, 31, 13, 37, 6, 0, time.FixedZone("UTC+8", 8*3600))
	windowStart := startOfDay(startsAt)

	sub := &UserSubscription{
		StartsAt:           startsAt,
		ExpiresAt:          startsAt.AddDate(0, 0, 60),
		MonthlyWindowStart: ptrTime(windowStart),
	}

	monthly := sub.MonthlyResetTime()
	require.NotNil(t, monthly)
	assert.True(t, startsAt.Add(30*24*time.Hour).Equal(*monthly),
		"legacy 午夜锚点应按 StartsAt+30d 计算重置时间，而不是窗口起点+30d")
}

// 日窗口不受本修正影响：DailyResetTime 保持 #5380 的日历日对齐语义。
// 基准取配置时区的 0 点（与 subscription_daily_midnight_reset_test.go 同构），
// 保证断言在任意本地时区下都成立。
func TestDailyResetTime_UnaffectedByWindowResetAnchor(t *testing.T) {
	base := timezone.StartOfDay(time.Date(2026, 7, 31, 12, 0, 0, 0, timezone.Location()))
	startsAt := base.Add(13*time.Hour + 37*time.Minute + 6*time.Second)
	windowStart := base // legacy 锚点：开通日 0 点

	sub := &UserSubscription{
		StartsAt:         startsAt,
		ExpiresAt:        startsAt.AddDate(0, 0, 30),
		DailyWindowStart: ptrTime(windowStart),
	}

	got := sub.DailyResetTime()
	require.NotNil(t, got)
	assert.True(t, got.Equal(base.AddDate(0, 0, 1)),
		"日窗口应保持日历日对齐（窗口起点所在日的次日 0 点）")
	assert.False(t, got.Equal(startsAt.Add(24*time.Hour)),
		"日窗口不应被 windowResetAnchor 修正成 StartsAt+24h")
}
