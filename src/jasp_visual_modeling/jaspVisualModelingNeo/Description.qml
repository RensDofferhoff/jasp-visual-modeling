import QtQuick
import JASP.Module

Description
{
	name			: "jaspVisualModelingNeo"
	title			: qsTr("Visual Modeling (NEO)")
	description		: qsTr("Graphically explore the dependencies between variables")
	icon			: "FlexplotLogo.svg"
	hasWrappers		: true
	preloadData		: false

	Analysis
	{
		title	: qsTr("Flexplot")
		qml		: "Flexplot.qml"
		func	: "flexplot"
	}

	Analysis
	{
		title	: qsTr("Linear Modeling")
		qml		: "linmod.qml"
		func	: "linmod"
	}

	Analysis
	{
		title	: qsTr("Mixed Modeling")
		qml		: "mixedmod.qml"
		func	: "mixedmod"
	}

	Analysis
	{
		title	: qsTr("Generalized Linear Modeling")
		qml		: "glinmod.qml"
		func	: "glinmod"
	}
}
