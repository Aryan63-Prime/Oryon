package com.oryon.ai.memory

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MemoryPrivacyFilterTest {

    @Test
    fun blocksBankingUpiWalletAndPasswordManagerPackages() {
        val blockedPackages = listOf(
            "com.google.android.apps.nbu.paisa.user",
            "com.phonepe.app",
            "net.one97.paytm",
            "in.org.npci.upiapp",
            "com.google.android.apps.authenticator2",
            "com.x8bit.bitwarden",
            "com.onepassword.android",
            "com.hdfc.mobilebanking",
            "com.example.cryptowallet",
        )
        blockedPackages.forEach { pkg ->
            assertTrue("Expected package $pkg to be blocked", MemoryPrivacyFilter.isPackageBlocked(pkg))
            assertFalse(
                "Blocked package $pkg must not allow indexing even benign text",
                MemoryPrivacyFilter.shouldAllowIndexing("Delivery arriving soon", pkg),
            )
        }
    }

    @Test
    fun rejectsOtpPinCvvCardNumbersAndPasswords() {
        val sensitiveNotes = listOf(
            "Your OTP is 482910 for login",
            "Use verification code 918273 within 5 mins",
            "482910 is your login code",
            "G-482910",
            "A/c XX1234 debited Rs 5000",
            "Do not share your UPI PIN 4455",
            "Enter CVV 841 on checkout",
            "My router password is secret_123",
            "Card 4111-2222-3333-4444 expires 08/29",
            "My PIN is 7845 for locker",
            "आपका ओटीपी 592014 है",
        )
        sensitiveNotes.forEach { note ->
            assertTrue("Expected sensitive rejection for: $note", MemoryPrivacyFilter.isContentSensitive(note))
            assertTrue("Expected shouldReject=true for: $note", MemoryPrivacyFilter.shouldReject(note, "com.whatsapp"))
            assertFalse(MemoryPrivacyFilter.shouldAllowIndexing(note, "com.whatsapp"))
            assertNotNull(MemoryPrivacyFilter.rejectionReason(note, "com.whatsapp"))
        }
    }

    @Test
    fun allowsOrdinaryNonSensitiveCrossAppMemories() {
        val allowed = listOf(
            "Flight AI-502 to Bengaluru departs at 14:30 Terminal 2" to "com.google.android.gm",
            "Amazon parcel will arrive tomorrow between 2pm and 5pm" to "in.amazon.mShop.android.shopping",
            "Buy milk at 6pm" to null,
            "Safety pin box is inside the top blue drawer" to null,
            "Kal subah 8 baje dentist appointment hai" to "com.whatsapp",
            "कल दोपहर 3 बजे मीटिंग है" to "com.google.android.calendar",
        )
        allowed.forEach { (text, pkg) ->
            assertFalse("Unexpected block for package $pkg", MemoryPrivacyFilter.isPackageBlocked(pkg))
            assertFalse("False positive sensitive match for: $text", MemoryPrivacyFilter.isContentSensitive(text))
            assertTrue("Should allow indexing: $text", MemoryPrivacyFilter.shouldAllowIndexing(text, pkg))
            assertNull(MemoryPrivacyFilter.rejectionReason(text, pkg))
        }

        assertFalse(MemoryPrivacyFilter.shouldAllowIndexing("abc", null))
    }
}
