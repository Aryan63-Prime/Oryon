package com.oryon.ai.agent

class WorkflowExecutor(
    private val dispatchTool: suspend (ToolDispatchSpec) -> Pair<Boolean, String>,
    private val requestBatchConfirmation: suspend (CompiledWorkflow) -> Boolean,
) {
    suspend fun execute(workflow: CompiledWorkflow): WorkflowExecutionOutcome {
        val startNs = System.nanoTime()

        if (workflow.steps.isEmpty()) {
            return WorkflowExecutionOutcome(
                workflow = workflow,
                succeeded = false,
                completedSteps = 0,
                totalSteps = 0,
                totalLatencyMs = elapsedMs(startNs),
                failedStepIndex = 0,
                failureMessage = "Workflow has no executable steps.",
            )
        }

        // Preserve PR 0A security invariant: any workflow with UI/external steps requires explicit approval.
        if (workflow.requiresConfirmation) {
            val approved = requestBatchConfirmation(workflow)
            if (!approved) {
                return WorkflowExecutionOutcome(
                    workflow = workflow,
                    succeeded = false,
                    completedSteps = 0,
                    totalSteps = workflow.steps.size,
                    totalLatencyMs = elapsedMs(startNs),
                    failedStepIndex = 0,
                    failureMessage = "Cancelled by user before execution.",
                )
            }
        }

        val summaries = mutableListOf<String>()
        workflow.steps.forEachIndexed { index, step ->
            val (ok, detail) = dispatchTool(ToolDispatchSpec(step.toolName, step.args))
            if (!ok) {
                return WorkflowExecutionOutcome(
                    workflow = workflow,
                    succeeded = false,
                    completedSteps = index,
                    totalSteps = workflow.steps.size,
                    totalLatencyMs = elapsedMs(startNs),
                    failedStepIndex = index,
                    failureMessage = detail.ifBlank { "Step ${index + 1} (${step.toolName}) failed." },
                    stepSummaries = summaries,
                )
            }
            summaries.add(detail)
        }

        return WorkflowExecutionOutcome(
            workflow = workflow,
            succeeded = true,
            completedSteps = workflow.steps.size,
            totalSteps = workflow.steps.size,
            totalLatencyMs = elapsedMs(startNs),
            stepSummaries = summaries,
        )
    }

    private fun elapsedMs(startNs: Long): Long =
        ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
}
