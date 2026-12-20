"""The statement the keyless analysis asks for on the operator's own data.

The product does not infer when a field exists in the business, so a test that
applies a baseline analysis to custom data states it first, as the page's
「预测时刻」 box and the CLI's `--prediction-moment` / `--available` do.
"""

MOMENT = "客户第一次留言时"


def confirm_inputs(service, session, analysis):
    """Confirm the moment and exactly the inputs of the draft about to be applied."""
    recipe = analysis.recipe
    assert recipe is not None and recipe.targets
    return service.confirm_inputs(
        session.session_id,
        session.revision,
        prediction_moment=MOMENT,
        available_columns=[field.column for field in recipe.inputs],
        target_column=recipe.targets[0].column,
        group_columns=list(recipe.group_columns),
    )


def state_moment(page):
    """Type the prediction moment into the page's box when the data asks for it."""
    box = next((item for item in page.text_input if item.label.startswith("预测时刻")), None)
    if box is not None:
        box.set_value(MOMENT).run()
        available = next(
            item for item in page.multiselect if item.label == "预测时已存在的输入字段"
        )
        available.set_value(list(available.options))
    return next(item for item in page.button if item.label == "生成基础分析并预览")
