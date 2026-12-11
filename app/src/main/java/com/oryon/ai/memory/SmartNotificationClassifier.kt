package com.oryon.ai.memory

import com.oryon.ai.agent.DecisionOption
import com.oryon.ai.agent.DecisionQuestion
import com.oryon.ai.agent.OryonDecisionEngine

enum class NotificationCategory {
    URGENT_PERSONAL,
    DELIVERY_TRAVEL,
    WORK_CALENDAR,
    PROMO_SPAM,
    GENERAL,
}

data class NotificationClassification(
    val category: NotificationCategory,
    val shouldIndex: Boolean,
    val urgencyScore: Float,
    val confidence: Float,
    val latencyMs: Long,
)

/**
 * Classifies non-sensitive notifications before Second Brain indexing to drop promotional spam.
 * Always executes [MemoryPrivacyFilter.shouldAllowIndexing] first before any embedding runs.
 */
class SmartNotificationClassifier(
    private val decisionEngine: OryonDecisionEngine,
) {
    suspend fun classify(text: String, sourcePackage: String? = null): NotificationClassification {
        // Hard privacy invariant: reject blocked packages & OTP/financial secrets before any scoring.
        if (!MemoryPrivacyFilter.shouldAllowIndexing(text, sourcePackage)) {
            return NotificationClassification(
                category = NotificationCategory.PROMO_SPAM,
                shouldIndex = false,
                urgencyScore = 0f,
                confidence = 1f,
                latencyMs = 0L,
            )
        }
        val clean = text.trim()
        if (PROMO_FAST_REGEX.containsMatchIn(clean)) {
            return NotificationClassification(
                category = NotificationCategory.PROMO_SPAM,
                shouldIndex = false,
                urgencyScore = 1f,
                confidence = 0.95f,
                latencyMs = 0L,
            )
        }

        val batch = decisionEngine.evaluateBatch(
            contextText = clean,
            questions = listOf(CATEGORY_QUESTION, URGENCY_QUESTION),
        )
        val catChoice = batch.choice(CATEGORY_QUESTION.id)
        val urgency = batch.score(URGENCY_QUESTION.id)?.score ?: 5f
        val category = when (catChoice?.selectedKey) {
            "URGENT_PERSONAL" -> NotificationCategory.URGENT_PERSONAL
            "DELIVERY_TRAVEL" -> NotificationCategory.DELIVERY_TRAVEL
            "WORK_CALENDAR" -> NotificationCategory.WORK_CALENDAR
            "PROMO_SPAM" -> NotificationCategory.PROMO_SPAM
            else -> NotificationCategory.GENERAL
        }
        val shouldIndex = category != NotificationCategory.PROMO_SPAM
        return NotificationClassification(
            category = category,
            shouldIndex = shouldIndex,
            urgencyScore = urgency,
            confidence = catChoice?.confidence ?: 0f,
            latencyMs = batch.totalLatencyMs,
        )
    }

    companion object {
        private val PROMO_FAST_REGEX = Regex(
            """(?i)\b(?:flat\s+\d+%\s*off|mega\s+sale|flash\s+sale|limited\s+time\s+offer|promo\s*code|coupon\s+code|cashback\s+offer|shop\s+now|buy\s+1\s+get\s+1|unsubscribe)\b""",
        )

        private val CATEGORY_QUESTION = DecisionQuestion.MultiChoice(
            id = "notif_category",
            prompt = "Classify incoming phone notification",
            options = listOf(
                DecisionOption(
                    key = "URGENT_PERSONAL",
                    label = "Urgent personal message or family update",
                    anchors = listOf(
                        "call me back urgent emergency hospital mom dad family",
                        "where are you reached home running late pickup",
                        "jaldi call karo ghar pahunch gaya",
                    ),
                ),
                DecisionOption(
                    key = "DELIVERY_TRAVEL",
                    label = "Package delivery, flight, train, or cab update",
                    anchors = listOf(
                        "order out for delivery amazon flipkart parcel arriving today",
                        "flight boarding gate terminal train pnr cab driver arrived",
                        "aapka parcel delivery ke liye nikal chuka hai",
                    ),
                ),
                DecisionOption(
                    key = "WORK_CALENDAR",
                    label = "Meeting reminder, deadline, or work message",
                    anchors = listOf(
                        "meeting starts in 15 minutes calendar reminder standup zoom",
                        "pull request review deadline project update report due",
                        "kal subah meeting reminder appointment dentist",
                    ),
                ),
                DecisionOption(
                    key = "PROMO_SPAM",
                    label = "Promotional ad, sale, discount, or marketing spam",
                    anchors = listOf(
                        "big billion sale discount offer coupon cashback shop now",
                        "special deal exclusive discount order food now free delivery offer",
                        "dhamaka sale heavy discount loot offer",
                    ),
                ),
            ),
            minConfidence = 0.35f,
        )

        private val URGENCY_QUESTION = DecisionQuestion.NumericScore(
            id = "notif_urgency",
            prompt = "Score notification urgency 0 to 10",
            lowAnchors = listOf("promotional sale newsletter weekly digest marketing offer"),
            highAnchors = listOf("urgent emergency call immediately flight gate closing meeting starting now"),
            minScore = 0f,
            maxScore = 10f,
        )
    }
}
